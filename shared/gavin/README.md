# Gavin's shared data and models

Publish here from the repo folder (this creates `data/` and `models/`):
```
python shared/share.py data  --owner gavin --subject gavin --tags main --from app/finger_data
python shared/share.py model --owner gavin app/models/fingers_gavin.joblib --note "what it was trained on"
```
(The hand-tracker CSVs stay in `testing/handMotion/`, where its commands expect them.)
