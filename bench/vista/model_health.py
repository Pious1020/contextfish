"""Persistent, bounded model cooldowns; one outage must not poison all models."""
from __future__ import annotations

from email.utils import parsedate_to_datetime
import json

BASE_COOLDOWN = 900
MAX_FAILURES = 3


def retry_delay(errors, now):
    delay=BASE_COOLDOWN
    for error in errors:
        raw=error.get('retry_after')
        if raw is None:
            continue
        try:
            value=float(raw)
        except (TypeError,ValueError):
            try:
                value=parsedate_to_datetime(raw).timestamp()-now
            except (TypeError,ValueError,OverflowError):
                continue
        delay=max(delay,value)
    return delay


def failure_scope(row):
    """Transport availability is model-local; unexplained integrity loss stops."""
    if row.get('grading_infrastructure_error') or row.get('audit')=='audit_failure':
        return 'campaign'
    errors=row.get('http_errors',[])
    if errors:
        return 'model'
    if row.get('halt_queue'):
        return 'campaign'
    return None


def record_failure(health, model, errors, now):
    state=health.setdefault('models',{}).setdefault(model,{})
    count=state.get('failures',0)+1
    permanent=any(e.get('status') in (400,401,403,404) for e in errors)
    disabled=permanent or count>=MAX_FAILURES
    state.update(failures=count,disabled=disabled,last_failure=now,
                 cooldown_until=now+max(retry_delay(errors,now),BASE_COOLDOWN*2**(count-1)),
                 reason='unavailable model/configuration' if permanent else 'provider availability error')
    # A burst affecting distinct models is evidence of a shared outage. Stop
    # requests until cooldown rather than walking through the entire catalog.
    recent=health.setdefault('recent_failures',[])
    recent[:]=[r for r in recent if now-r['time']<=60]
    recent.append({'model':model,'time':now})
    if len({r['model'] for r in recent})>=2:
        health['shared_cooldown_until']=max(health.get('shared_cooldown_until',0),state['cooldown_until'])
    return state


def ready(health, model, now):
    state=health.get('models',{}).get(model,{})
    return not state.get('disabled',False) and max(state.get('cooldown_until',0),health.get('shared_cooldown_until',0))<=now


def next_ready_time(health, models, now):
    times=[max(now,health.get('shared_cooldown_until',0),health.get('models',{}).get(m,{}).get('cooldown_until',0))
           for m in models if not health.get('models',{}).get(m,{}).get('disabled',False)]
    return min(times) if times else None


def qualified_models(paths, now):
    """Old success establishes qualification; later failures seed cooldowns."""
    ordered=sorted(paths,key=lambda p:p.stat().st_mtime)
    reports=[(p,json.loads(p.read_text())) for p in ordered]
    models=sorted({m for _,r in reports for m in r['qualified_models']})
    health={'models':{},'recent_failures':[]}
    for path,report in reports:
        observed=path.stat().st_mtime
        for row in report.get('results',[]):
            model=row['model']
            if model not in models:
                continue
            if row.get('qualified'):
                health['models'][model]={'failures':0,'disabled':False,'cooldown_until':0}
            elif row.get('availability_error'):
                record_failure(health,model,row['availability_error'],observed)
    return models,health
