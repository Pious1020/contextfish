"""Crossing midnight must not change a frozen checkpoint's provider payload."""
import json
from pathlib import Path
import shutil
import subprocess

import pytest


def test_clock_freeze_preserves_checkpoint_updates_and_unrelated_messages():
    node=shutil.which("node")
    if not node:pytest.skip("Node required for native OpenCode plugin checks")
    module=Path(__file__).resolve().parents[1]/"bench/neural/opencode_checkpoint_plugin/server.js"
    code="""
import {freezeObservableClock} from MODULE;
const preserved="Today's date is now: Thu Oct 15 2026";
const body={instructions:"system\\nToday's date: Fri Oct 16 2026\\nother",input:[
 {type:'message',role:'developer',content:preserved},
 {type:'message',role:'developer',content:"Today's date is now: Fri Oct 16 2026"},
 {type:'message',role:'user',content:"Today's date is now: Fri Oct 16 2026"},
 {type:'function_call_output',call_id:'read',output:"Today's date is now: Fri Oct 16 2026"}
]};
const result=freezeObservableClock(body,{date:'Thu Oct 15 2026',preservedUpdates:[preserved]});
process.stdout.write(JSON.stringify({result,original:body}));
""".replace("MODULE",json.dumps(module.as_uri()))
    value=json.loads(subprocess.check_output([node,"--input-type=module","-e",code],text=True))
    frozen=value["result"]["body"]
    assert len(frozen["input"])==3
    assert frozen["input"][0]["content"].endswith("Thu Oct 15 2026")
    assert frozen["input"][1:]==value["original"]["input"][2:]
    assert frozen["instructions"]=="system\nToday's date: Thu Oct 15 2026\nother"
    assert len(value["original"]["input"])==4
    assert len(value["result"]["changes"])==2
