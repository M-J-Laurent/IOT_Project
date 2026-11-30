# Shared data and models

One folder per person. Each person only publishes into their own folder, so you never overwrite each other.

```
shared/
  jayzs/
    data/<subject>/<session>/    recordings (.csv.gz + .json), plus data/<subject>/cam_calib.json
    models/                      fingers_*.joblib + a .json describing each
  gavin/
    data/ ...                    (created the first time Gavin publishes)
    models/ ...
```

Publish (run from the repo folder):
```
python shared/share.py data  --owner jayzs --subject jay --tags main
python shared/share.py model --owner jayzs app/models/fingers_jay.joblib --note "what it was trained on"
python shared/share.py data  --owner gavin --subject gavin --tags main --from app/finger_data
python shared/share.py list
```

Use:
```
python app/train_fingers.py --subject jay --data shared/jayzs/data      # one person's recordings
python app/train_fingers.py --subject jay --data shared                 # search everyone's folders for that subject
python app/glovesense.py live --fingers trained --finger-model shared/jayzs/models/fingers_jay.joblib
```
Without `--finger-model` the app uses your local `app/models/` first, otherwise the most recently *published* shared
model - which may be your partner's, and a finger model works best for the person whose data trained it.

Only what you publish here goes to git; the working folders (`testing/fingerMotion/data`, `app/finger_data`,
`app/models`) stay private. Model files are Python pickles: only load each other's, with the scikit-learn version in
`app/requirements.txt`.
