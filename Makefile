CFG=config/experiment.yaml
PY=.venv/bin/python

venv:      ; python3 -m venv .venv && $(PY) -m pip install --upgrade pip
install:   ; $(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
test:      ; $(PY) -m pytest -q
sample:    ; $(PY) -m appraisal_audit.cli sample --config $(CFG)
leakage:   ; $(PY) -m appraisal_audit.cli leakage --config $(CFG)
pilot:     ; $(PY) -m appraisal_audit.cli run --config $(CFG) --limit 5
run:       ; $(PY) -m appraisal_audit.cli run --config $(CFG)
run-fake:  ; $(PY) -m appraisal_audit.cli run --config $(CFG) --fake
analyze:   ; $(PY) -m appraisal_audit.cli analyze --config $(CFG)
dbt:       ; cd dbt && dbt seed --profiles-dir . && dbt build --profiles-dir .
dashboard: ; $(PY) dashboard/app.py
