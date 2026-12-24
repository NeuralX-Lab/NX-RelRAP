"""Run the original SDM TaskGraph construction on CPU, including both joins."""
import dataclasses
import torch
from sdm.models.kumo.relational.task import TaskGraph
from sdm import RelatedTables
original=TaskGraph.from_input
calls=0
def host_graph(cls,x,related_tables,num_hops=None):
    global calls
    calls+=1
    device=x.device
    def note(stage):
        if calls<=10 or calls%100==0:
            print('host graph',calls,stage,tuple(x.shape),flush=True)
    note('project keys only')
    keys={k:[] for k in related_tables.tables}
    for r in related_tables.relationships:
        if r.left_table in keys and r.right_table in keys:
            keys[r.left_table].extend(r.left_columns)
            keys[r.right_table].extend(r.right_columns)
    for link in related_tables.task_links:
        keys[link.table].extend(link.table_columns)
    def project(k,v):
        names=list(dict.fromkeys(keys[k]))
        if not names:
            from sdm import TableTensor,ColumnarTensor
            return TableTensor(columns={'id':('_unused_key_',)},id=ColumnarTensor((torch.arange(len(v)),)))
        return v[names].cpu()
    if calls==1:
        print("graph ID columns only",keys,related_tables.task_links[0].task_columns,flush=True)
    cpu_tables=RelatedTables(tables={k:project(k,v) for k,v in related_tables.tables.items()},
        relationships=related_tables.relationships,task_links=related_tables.task_links)
    note('cpu graph')
    task=original(x[list(related_tables.task_links[0].task_columns)].cpu(),cpu_tables,num_hops)
    graph=task.graph
    assert graph.row.device.type=='cpu'
    note('transfer indices')
    g=dataclasses.replace(graph,**{k:getattr(graph,k).to(device) for k in ('row','col','colptr','edge_type')})
    return dataclasses.replace(task,x=x,related_tables=related_tables,graph=g,
        readout_index=task.readout_index.to(device),
        task_row_by_table={k:v.to(device) for k,v in task.task_row_by_table.items()})
def install():
    TaskGraph.from_input=classmethod(host_graph)
    print('Host TaskGraph enabled. Joins, offset add, graph sort, reachability on CPU.',flush=True)
