.PHONY: setup baseline train eval run test quick
TRAIN_ARGS ?=
EVAL_ARGS ?=
setup:
	python -m pip install -r requirements.txt
baseline:
	python -m src.evaluate --tuned none-yet $(EVAL_ARGS)
train:
	python -m src.train $(TRAIN_ARGS)
eval:
	python -m src.evaluate $(EVAL_ARGS)
run: quick
quick:  # small CPU-friendly run to check everything works end to end
	python -m src.train --model openai/whisper-tiny --steps 10 --max-rows 40 --batch-size 2 --out models/whisper-tiny-edacc
	python -m src.evaluate --base openai/whisper-tiny --tuned models/whisper-tiny-edacc --max-rows 80
test:
	python -m pytest -q
