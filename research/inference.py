"""State inference from a compatible checkpoint; no training or HTTP side effects."""
from datetime import datetime, timezone
from .data import Timeline, dt, ACTIVITIES, SCALES, inference_rows
from .data_modes import data_mode


def infer_state(engine,p,at=None,data_mode_='real'):
    data_mode_=data_mode(data_mode_)
    at=(engine.preview_at(p,data_mode_,at) if hasattr(engine,'preview_at')
        else dt(at or datetime.now(timezone.utc)))
    rows=engine.rows(p,data_mode_)
    rows,source=inference_rows(rows,at,p)
    response=_infer_lstm(engine,p,at,data_mode_,rows)
    if data_mode_!='real':
        response['sensor_source']=source
        response['preview_support']=True
    from .delivery import apply_delivery
    response=apply_delivery(engine,p,at,data_mode_,rows,response)
    if response.get('current') is not None:
        _comparisons(response,Timeline([r for r in rows if r['kind'] in ('narrative','correction')]),at)
    return response


def _infer_lstm(engine,p,at,data_mode_,rows):
    status=engine.status(p,data_mode_)
    response=dict(at=at.isoformat(timespec='milliseconds'),source='model',status='untrained',current=None,daily=None,comparisons={},activity=None,
                  data_mode=data_mode_,contains_sample=data_mode_!='real' or p==engine.sample_participant,model=status)
    checkpoint=engine.read_path(p,data_mode_,'active.pt')
    if not checkpoint.exists():return response
    import numpy as np
    import torch
    from .model import HierarchicalLSTM
    from .train import batch
    from .data import VERSION, FEATURES
    from .delivery import read_checkpoint
    state,response['model_id']=read_checkpoint(checkpoint)
    if data_mode_!='real':
        from .data_modes import resolved_sample_participant, sample_manifest_identity
        selected=resolved_sample_participant(engine.store,p,engine.sample_participant)
        manifest_hash=sample_manifest_identity(engine.store,data_mode_,selected,engine.sample_manifest)
        if state['report'].get('sample_manifest_hash')!=manifest_hash:
            response['status']='generation_changed';return response
    if state.get('version')!=VERSION or state.get('features')!=FEATURES:
        response['status']='incompatible_checkpoint';return response
    timeline=Timeline(rows,text_model=engine.config.get('text_model') or state['report'].get('text_model'))
    identity=timeline.encoder.identity if timeline.encoder else 'character-ngram-v1'
    if identity!=state['report'].get('text_identity',identity):
        response['status']='text_encoder_changed';return response
    model=HierarchicalLSTM(**state['settings']);model.load_state_dict(state['weights']);model.eval()
    # Do not display unvalidated heads, stale data, or synthetic/random outputs as measured states.
    events=[e for e in timeline.events if e[0]<=at and dt(e[2].get('_available_at', e[2].get('received_at', e[0])))<=at and e[1] in ('key','session','switchbot','switchbot_observation','heartbeat')]
    if not events or (at-events[-1][0]).total_seconds()>3600:
        response['status']='observation_unknown';return response
    with torch.no_grad():
        outputs={}
        for scope in ('current','daily'):
            result=model(batch([timeline.sample(at,scope)],'cpu',torch.tensor(state['mean']),torch.tensor(state['std'])))
            outputs[scope]=result[scope][0].numpy()
            if scope=='current':activity_prob=torch.softmax(result['activity'][0],dim=-1)
        if state['report'].get('activity_train_n',0)>=10 and state['report']['validation']['activity_n']>=3 and activity_prob.max().item()>=.6:
            response['activity']=dict(label=ACTIVITIES[activity_prob.argmax().item()],source='model',score=float(activity_prob.max()),note='uncalibrated class score')
    response['status']='ready';response['model']=state['report']
    for scope,pred in outputs.items():
        response[scope]={}
        for i,k in enumerate(SCALES):
            valid=state['report']['validation'][scope][k]
            supported=state['report']['support'][scope][i]>=10 and valid['n']>=3
            response[scope][k]=dict(value=float(pred[i]) if supported else None,status='estimated' if supported else 'insufficient_labels',validation=valid)
    if all(v['value'] is None for scope in ('current','daily') for v in response[scope].values()):response['status']='insufficient_labels'
    return response


def _comparisons(response,timeline,at):
    """Comparisons describe the delivered value, including provisional values."""
    import numpy as np
    # 追加: discoveryでは受信済みでも対象時刻が未来の訂正を比較から除く。
    discovery = response.get('architecture') == 'discovery'
    past=[l for l in timeline.labels if l.scope=='current' and l.available<at and (not discovery or l.at<at)]
    activity=timeline.activity_at(at)
    groups={'all':past,'time':[l for l in past if l.at.hour==at.hour],
            'weekday':[l for l in past if l.at.weekday()==at.weekday()],
            'activity':[l for l in past if activity>=0 and l.activity==activity]}
    for name,group in groups.items():
        result={}
        for i,k in enumerate(SCALES):
            values=[float(l.values[i]) for l in group if np.isfinite(l.values[i])]
            item=(response['current'] or {}).get(k, {})
            value=item.get('value')
            enough=len(values)>=(1 if discovery else 5) and value is not None
            result[k]=dict(n=len(values),mean=float(np.mean(values)) if values else None,
                           difference=value-float(np.mean(values)) if enough else None,
                           z=(value-float(np.mean(values)))/max(float(np.std(values)),.5) if enough else None,
                           status='available' if enough else 'insufficient_data')
            if discovery:  # 追加: 比較に使った表示値の由来を保持する。
                sparse = 0 < len(values) < 5
                result[k].update(source=item.get('source'), estimate_provisional=item.get('provisional', False),
                                 reference_provisional=sparse, provisional=enough and (sparse or item.get('provisional', False)))
        response['comparisons'][name]=result

