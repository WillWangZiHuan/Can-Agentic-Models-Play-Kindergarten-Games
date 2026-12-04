"""Provider-reported usage and explicitly supplied flat-rate estimates, not bills."""
import math


def validate_rates(rates):
    if rates is None:
        return
    if type(rates) is not dict or set(rates) != {'input','cached_input','output','source'}:
        raise ValueError('Rates require input/cached_input/output USD per million and a source')
    if type(rates['source']) is not str or not rates['source'].strip():
        raise ValueError('Rate source required')
    for key in ('input','cached_input','output'):
        value = rates[key]
        if type(value) not in (int,float) or not math.isfinite(value) or value < 0:
            raise ValueError('Invalid rate')


def usage_record(response, rates=None):
    usage = response.get('usage')
    row = {'input_tokens':None,'output_tokens':None,'cached_input_tokens':None,
           'reasoning_tokens':None,'estimated_usd':None,'cost_basis':'unknown'}
    if type(usage) is not dict:
        return row
    def count(value):
        return value if type(value) is int and value >= 0 else None
    row['input_tokens'] = count(usage.get('input_tokens'))
    row['output_tokens'] = count(usage.get('output_tokens'))
    details = usage.get('input_tokens_details') or {}
    output_details = usage.get('output_tokens_details') or {}
    if type(details) is dict:
        row['cached_input_tokens'] = count(details.get('cached_tokens'))
    if type(output_details) is dict:
        row['reasoning_tokens'] = count(output_details.get('reasoning_tokens'))
    i, o, c = (row[k] for k in ('input_tokens','output_tokens','cached_input_tokens'))
    # Do not guess price tiers, cache-write billing, discounts, or missing counts.
    extra_cache = type(details) is dict and details.get('cache_write_tokens', 0) != 0
    if rates and None not in (i,o,c) and c <= i and not extra_cache:
        row['estimated_usd'] = ((i-c)*rates['input'] + c*rates['cached_input'] + o*rates['output'])/1e6
        row['cost_basis'] = 'configured_flat_rates_not_a_bill'
    return row


def aggregate(rows):
    keys = ('input_tokens','output_tokens','cached_input_tokens','reasoning_tokens','estimated_usd')
    return {key: sum(r[key] for r in rows) if rows and all(r[key] is not None for r in rows) else None
            for key in keys}
