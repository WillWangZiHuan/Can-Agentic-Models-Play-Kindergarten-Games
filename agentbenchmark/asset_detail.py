"""Attach the authored product assets, keeping colliders and task state separate."""


def refine(stage,scene):
    bodies=scene.mapping();task=scene.task
    from .model_assets import replace_visual
    from .appearance import ASSETS
    import json
    replacements={
        'grocery':{'milk':'milk','pasta':'pasta','can':'can','apple':'apple','eggs':'eggs'},
        'sweep':{'bin':'bin','dustpan':'dustpan','brush':'brush'},
        'wipe':{'cloth':'cloth','plate':'plate','mug':'mug','spoon':'teaspoon'},
        'goalkeeper':{'launcher_player':'football_player','launcher':'football_kicking_leg','paddle':'goalkeeper_paddle'},
        'train':{'locomotive':'locomotive','wagon_load':'wagon','wagon_unload':'wagon'},
        'catch':{'cup':'catch_cup'},'carry':{'spoon':'carry_spoon'},
        'push':{'pusher':'pusher'},'curling':{'pusher':'pusher'}}
    catalog={}
    for filename in ['stock_catalog.json','fixture_catalog.json','small_catalog.json','finish_catalog.json']:
        catalog.update(json.loads((ASSETS/'models'/filename).read_text()).get(task,{}))
    for body,asset in {**catalog,**replacements.get(task,{})}.items():
        if task == 'curling' and scene.parameters.get('stroke_mode') == 'hand_only' and body in ('pusher','pusher_rest'):
            continue
        replace_visual(stage,body,asset,bodies[body].color,
                       stained=task in ("tower","cantilever") and bodies[body].role=="material")
    stage.GetRootLayer().customLayerData={**stage.GetRootLayer().customLayerData,'product_finish':'structural-rebuild-development-v2'}
