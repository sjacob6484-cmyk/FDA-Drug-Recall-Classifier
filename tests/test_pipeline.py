import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from train import load, LABELS

def test_cleaning(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows=[dict(reason_for_recall='Class I  defect',product_description='Drug',classification='Class I',event_id='1',recall_number='A'),dict(reason_for_recall='other defect',product_description='Drug',classification='Class II',event_id='1',recall_number='B')]
    (tmp_path/'recalls.json').write_text(json.dumps(rows+[rows[0]]))
    d=load(3)
    assert len(d)==2
    assert 'Class I' not in d.text.iloc[0]
    assert d.label.tolist()==[0,1]
