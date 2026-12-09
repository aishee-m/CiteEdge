DATASET=nfcorpus
MODEL=citeedge  # doc, wo-cluster, centroid

s2orc:
	python preprocess.py s2orc download
	python preprocess.py s2orc process
	python preprocess.py s2orc analyze
	python preprocess.py s2orc separate

train:
	python train.py collect
	python train.py corpus
	python train.py cluster
	python train.py train

cluster:
	python preprocess.py -d ${DATASET} cluster
	python train.py -d ${DATASET} inference

vs:
	python train.py index -d ${DATASET} -m ${MODEL}

prepare:
	python preprocess.py -d ${DATASET} corpus
	python preprocess.py -d ${DATASET} index

embed:
	CUDA_VISIBLE_DEVICES=0 VLLM_ATTENTION_BACKEND=XFORMERS python -m vllm.entrypoints.openai.api_server \
	  --model parasail-ai/GritLM-7B-vllm --task embed --port 8001

retrieval:
	python preprocess.py -d ${DATASET} retrieval
	python downstream.py -d ${DATASET} retrieve -m ${MODEL}
	python evaluation.py -d ${DATASET} retrieve


preliminary:
	python train.py collect
	python train.py corpus
	python train.py cluster

	# preprocess.yaml:: corpus: semantic
	python preprocess.py -d nfcorpus corpus
	python preprocess.py -d nfcorpus index
	python preprocess.py -d nfcorpus cluster
	python preliminary.py index -d nfcorpus -m centroid
	python preprocess.py -d nfcorpus retrieval
	python downstream.py -d nfcorpus retrieve -m doc
	python downstream.py -d nfcorpus retrieve -m wo-cluster
	python downstream.py -d nfcorpus retrieve -m centroid
	python evaluation.py -d nfcorpus retrieve


main_commands:
	make s2orc
	python pretrain.py


baselines:
	python baselines/run_cgrag.py  # train CGRAG
	python baselines/run_litfm.py  # train LitFM
