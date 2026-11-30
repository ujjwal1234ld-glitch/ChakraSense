"""Create the offline replay from predictions by the released models."""
import json

from evaluate_coastal import evaluate
from predict import HERE, load_model


def render():
    scores,records=evaluate()
    data,summary,threshold={},{},{}
    for mode,k in (("track","track"),("satellite","sat")):
        data[k]=records[mode]
        which="coastal" if mode=="track" else "previous"
        s=scores[mode]["test"][which]
        persistence=scores[mode]["test"]["persistence"]["wind_mae"]
        summary[k]=(f"Wind MAE {s['wind_mae']:.2f} kt versus {persistence:.2f} kt for persistence. "
                    f"RI: {s['tp']} detected, {s['fn']} missed and {s['fp']} false flags.")
        model=load_model(mode)
        threshold[k]=round(100*model.get("coastal",model)["threshold"])
    html=(HERE/"replay_template.html").read_text(encoding="utf-8")
    for token,value in [("DATA",data),("SUMMARY",summary),("THRESHOLD",threshold)]:
        html=html.replace(f"/*__{token}__*/",json.dumps(value,separators=(",",":")))
    return html


if __name__=="__main__":
    (HERE/"Replay.html").write_text(render(),encoding="utf-8")
