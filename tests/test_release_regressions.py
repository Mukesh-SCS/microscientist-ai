"""Regression checks for release review, independent of sponsor data/API keys."""
from fastapi.testclient import TestClient
from studio.api.main import app
from studio.api.claude_agent import execute_tool, ToolContext
from studio.api.studio_sessions import create_studio_session, bind_context, grant_reference_reveal


def test_client_flag_cannot_create_lock():
    sess = create_studio_session()
    b = bind_context(sess, field="brass_eval", policy="M2_reliability_fusion", region_id="x", run_id="v3_completion", client_replay_state="locked", client_lock_verified=True, planning_mode=True)
    assert not b["target_lock_verified"] and not b["reference_reveal_allowed"]


def test_scope_change_revokes_reference_grant():
    sess = create_studio_session()
    sess.field_id, sess.policy_id, sess.run_id, sess.region_id = "brass_eval", "M2_reliability_fusion", "v3_completion", "r1"
    grant_reference_reveal(sess)
    b = bind_context(sess, field=sess.field_id, policy=sess.policy_id, region_id="r2", run_id=sess.run_id, client_replay_state="revealed", client_lock_verified=True, planning_mode=False)
    assert not b["reference_reveal_allowed"] and b["replay_state"] == "survey"


def test_static_lock_hash_and_retrospective_scope():
    c = TestClient(app)
    sess = c.post('/api/agent/session').json()['session_id']
    body = dict(session_id=sess,field='brass_eval',policy='M2_reliability_fusion',run_id='v3_completion',region_id='brass_eval:M2_reliability_fusion:r1')
    wrong = dict(body, region_id='fabricated:r1')
    assert not c.post('/api/agent/verify-lock',json=wrong).json()['verified']
    assert c.post('/api/agent/reveal',json=body).status_code == 403
    assert c.post('/api/agent/verify-lock',json=body).json()['verified']
    assert c.post('/api/agent/reveal',json=dict(body,run_id='v2_correction')).status_code == 403
    assert c.post('/api/agent/reveal',json=body).json()['retrospective_only']
    metrics = c.get('/api/results/window-metrics',params={k:v for k,v in body.items() if k!='region_id'}).json()
    assert metrics['scoring_withheld'] is False
    assert len(metrics['rows']) == 1 and metrics['rows'][0]['region_id']==body['region_id']
    assert c.get('/api/results/window-metrics',params=dict(field='polymer_fine',policy=body['policy'],run_id=body['run_id'],session_id=sess)).json()['scoring_withheld']


def test_prospective_offline_and_registration_do_not_leak_scores():
    c=TestClient(app)
    result=c.post('/api/agent/ask',json=dict(question='Compare all coverage and random p95',field='brass_eval',run_id='v3_completion',force_offline=True,planning_mode=True)).json()
    assert result['calculated_evidence']==[] and result['reliability_status']=='WITHHELD'
    ctx=ToolContext(run_id='v3_completion',field='brass_eval',policy='M2_reliability_fusion',region_id='x',planning_mode=True)
    out=execute_tool('check_registration',{},ctx)
    assert 'sensitivity_rows_sample' not in out


def test_static_replay_result_withheld_before_explicit_review():
    c=TestClient(app)
    result=c.get('/api/replay/steps').json()['steps'][-1]['result']
    assert result=={'status':'NA'}
