.PHONY: setup baseline train eval test quick
setup:
	python -m pip install -r requirements.txt
baseline:
	python -m src.evaluate --tuned none-yet
train:
	python -m src.train
eval:
	python -m src.evaluate
quick:  # small CPU-friendly run to check everything works end to end
	python -m src.train --model openai/whisper-tiny --steps 50 --max-rows 300 --out models/whisper-tiny-edacc
	python -m src.evaluate --base openai/whisper-tiny --tuned models/whisper-tiny-edacc --max-rows 200
test:
	python -m pytest -q
