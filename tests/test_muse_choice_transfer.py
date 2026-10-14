"""Message boundaries and future-action isolation in the native Muse adapter."""
import importlib.util
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).parents[1]/'bench/vista'))
spec=importlib.util.spec_from_file_location('muse_choices',Path(__file__).parents[1]/'bench/vista/evaluate_muse_choices.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def event(kind,message,tool=None,path=None):
    part={'messageID':message,'id':message+'-'+str(tool)}
    if tool:
        part.update(tool=tool,state={'status':'completed','input':{'pattern':'validate','path':path or '/repo'},
                                    'output':'/repo/a.py:\n Line 10: def validate()\n/repo/b.py:\n Line 20: def validate()'})
    return {'type':kind,'part':part}


def extract(events):
    return mod.extract_events({'workspace':'/repo','prompt':'Fix validation','model':'muse'}, {'task':'example__repo-1'},events)


def test_next_read_is_label_not_feature():
    prefix=[event('tool_use','search','grep'),event('step_finish','search')]
    a,_=extract(prefix+[event('tool_use','next','read','/repo/a.py'),event('step_finish','next')])
    b,_=extract(prefix+[event('tool_use','next','read','/repo/b.py'),event('step_finish','next')])
    assert a[0]['x']==b[0]['x']
    assert a[0]['y']==[1,0,0]
    assert b[0]['y']==[0,1,0]


def test_unfinished_next_message_is_censored():
    choices,counts=extract([event('tool_use','search','grep'),event('step_finish','search'),event('step_start','next')])
    assert choices==[]
    assert counts['censored_next_message']==1


def test_finished_text_only_message_is_other_not_later_read():
    choices,_=extract([event('tool_use','search','grep'),event('step_finish','search'),
                       event('step_finish','text-only'),event('tool_use','later','read','/repo/a.py'),event('step_finish','later')])
    assert choices[0]['y']==[0,0,1]


def test_parallel_reads_are_multiple_positive_labels():
    a=event('tool_use','next','read','/repo/a.py')
    b=event('tool_use','next','read','/repo/b.py');b['part']['id']='second'
    choices,_=extract([event('tool_use','search','grep'),event('step_finish','search'),a,b,event('step_finish','next')])
    assert choices[0]['y']==[1,1,0]
