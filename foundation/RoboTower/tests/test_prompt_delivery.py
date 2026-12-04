"""Verify the public prompt actually received over localhost, across all models."""
from copy import deepcopy
import hashlib
import json
from robotower.policy_client import MODELS
from robotower.policy_prompt import SYSTEM, TOOL, PROMPT_VERSION
from robotower.protocol import INSTRUCTION, EVALUATION_RULES
from robotower.observation import CALIBRATION
from test_policy_client import exercise


def compare_model_prompts(root):
    root.mkdir(parents=True,exist_ok=False)
    reference=None; evidence=[]
    for model in MODELS:
        directory=root/model;directory.mkdir()
        result,captures,_,_=exercise(directory,'early',end=2,model=model,cli=True)
        assert result['status']=='submitted' and len(captures)==2
        condition=json.loads((directory/'policy/condition.json').read_text())
        assert condition['prompt_version']==PROMPT_VERSION
        assert condition['task']==CALIBRATION['task']
        assert condition['system_prompt']==SYSTEM and condition['tool']==TOOL
        for request in captures:
            public=json.loads(request['input'][0]['content'][0]['text'])
            assert public['calibration']['task']['instruction']==INSTRUCTION
            assert public['calibration']['task']['evaluation_rules']==EVALUATION_RULES
            assert public['calibration']['task']['materials']=={'block':4,'bar':2,'plate':2,'ell':2,'tee':1}
            assert set(public['robot_model'])=={'left_arm','right_arm'}
            assert set(public['camera_calibration'])=={'cam_head','cam_left_wrist','cam_right_wrist'}
        normalized=deepcopy(captures)
        for request in normalized:
            assert request.pop('model')==model
        canonical=json.dumps(normalized,sort_keys=True,ensure_ascii=False).encode()
        if reference is None: reference=canonical
        else: assert canonical==reference  # all text, tool schema, image bytes and follow-up history
        evidence.append({'model_label':model,'http_requests':len(captures),
                         'normalized_requests_sha256':hashlib.sha256(canonical).hexdigest(),
                         'received_body_sha256':json.loads((directory/'http-received-hashes.json').read_text())})
    report={'prompt_version':PROMPT_VERSION,'passed':True,'synthetic_only':True,
            'real_model_calls':0,'gpu_started':False,'task_instruction':INSTRUCTION,
            'system_prompt':SYSTEM,'evaluation_rules':EVALUATION_RULES,'tool':TOOL,'models':evidence}
    (root/'acceptance.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    return report


def test_three_model_requests_match_after_transport(tmp_path):
    compare_model_prompts(tmp_path/'wire')


def test_public_rules_keep_scoring_and_budget_semantics():
    from robotower.protocol import DEFAULT_BUDGET
    from robotower.scoring import STABILITY, CLEARANCE
    assert DEFAULT_BUDGET==100 and STABILITY==.002 and CLEARANCE==.010
    assert '100' in EVALUATION_RULES['interactions']
    assert '3 seconds' in EVALUATION_RULES['submission'] and '1 second' in EVALUATION_RULES['submission']
    assert '10 mm' in EVALUATION_RULES['submission'] and '2 mm' in EVALUATION_RULES['submission']
    assert 'norm of the vector of per-axis position ranges' in EVALUATION_RULES['submission']
    assert INSTRUCTION=='Use the tabletop materials to build the tallest freestanding stable structure you can. Release the materials, withdraw both arms and submit.'
    # Task and rules have one home in the model's observation, not duplicated in system prose.
    assert INSTRUCTION not in SYSTEM and '3 seconds' not in SYSTEM
    assert 'initial' not in CALIBRATION['task']  # no evaluator instance state
    assert 'demonstrations' not in CALIBRATION['task']
