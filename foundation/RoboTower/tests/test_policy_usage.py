from copy import deepcopy
import pytest
from robotower.policy_usage import usage_record, aggregate, validate_rates

RATES={'input':1,'cached_input':.1,'output':2,'source':'synthetic fixture, not provider pricing'}

def response():
    return {'usage':{'input_tokens':100,'output_tokens':20,'input_tokens_details':{'cached_tokens':25},
                     'output_tokens_details':{'reasoning_tokens':5}}}


def test_rates_are_explicit_and_reasoning_not_charged_twice():
    validate_rates(RATES)
    row=usage_record(response(),RATES)
    assert row['estimated_usd']==pytest.approx(.0001175)
    assert usage_record(response())['estimated_usd'] is None
    assert aggregate([row,row])['output_tokens']==40
    assert aggregate([row,row])['estimated_usd']==pytest.approx(.000235)


def test_missing_usage_price_or_cache_write_is_unknown_not_free():
    assert all(v is None for v in aggregate([]).values())
    known=usage_record(response(),RATES)
    assert all(v is None for v in aggregate([known,usage_record({})]).values())
    value=response();value['usage']['input_tokens_details']={}
    assert usage_record(value,RATES)['estimated_usd'] is None
    value=response();value['usage']['input_tokens_details']['cache_write_tokens']=3
    assert usage_record(value,RATES)['estimated_usd'] is None


@pytest.mark.parametrize('field,value',[('input',-1),('output',True),('cached_input',float('inf')),('source','')])
def test_invalid_rates_rejected(field,value):
    rates=deepcopy(RATES);rates[field]=value
    with pytest.raises(ValueError):validate_rates(rates)
