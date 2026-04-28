# Executive Summary

Retrieval for deep research (“deep search”) has evolved dramatically in recent years. Traditional IR (e.g. BM25) has been joined by learned retrievers and multi-stage pipelines integrating large language models. Dense dual-encoder models (e.g. DPR【9†L21-L29】, Contriever【27†L62-L70】) embed queries and documents into vectors, enabling semantic search; late-interaction models (ColBERT【19†L18-L26】) allow finer token-level matching; and hybrid sparse/dense approaches (e.g. SPLADE【31†L53-L61】) attempt to combine lexical exact-match with learned features. Advanced training strategies like contrastive loss with in-batch negatives (DPR), hard negatives (RocketQA【42†L153-L162】, ANCE【25†L59-L66】), and distillation from cross-encoders (RocketQA, Cadet【43†L43-L52】) significantly improve retrievers. Benchmarks like MS MARCO, TREC-DL, BEIR【29†L61-L69】 and domain-specific datasets (BioASQ, NQ, etc.) measure performance via metrics (Recall@K, MRR, nDCG@K) over diverse tasks. Multilingual (Mr. TyDi【51†L51-L60】, MIRACL) and multimodal (MMDocIR【33†L53-L62】, RAVENEA【34†L23-L32】【34†L40-L48】) benchmarks have emerged to stress test retrieval and RAG in non-English and visual settings.  

Beyond retrieval, pipelines often include re-ranking (e.g. cross-encoder / MonoT5 rerankers), answer generation, and summarization to refine outputs. Retrieval-augmented agents (RAG) combine retrievers with generation to answer complex questions; recent work formalizes **Agentic IR/RAG** (plans, memory, multi-step search)【13†L281-L290】【48†L53-L62】. Systems manage long context via memory modules (episodic/semantic memory) and conversation history. Leading open-source tools (LangChain, LlamaIndex, Haystack) and commercial agents (ChatGPT plugins, Bing, Perplexity AI) use these ideas. Open problems include effective evaluation, scalability, multi-hop and multi-modal reasoning, and maintaining up-to-date knowledge. This report surveys seminal and recent papers across IR and ML venues (SIGIR, NeurIPS, ACL, etc.), summarizing architectures, datasets, training, benchmarks, agentic systems, and practical deployments, with comparisons and citations to primary sources.

## Retrieval Architectures

- **Sparse models (bag-of-words):** Traditional IR uses inverted index (TF-IDF/BM25) for exact matching. These remain strong baselines and are robust across domains【29†L61-L69】. Learned sparse models (e.g. SPLADE【31†L53-L61】) use BERT to produce sparse term-weight expansions, achieving state-of-the-art among lexical/dense hybrids on benchmarks.
- **Dense dual-encoders:** Models like DPR (Dual-Encoder) encode query and doc separately with BERT and retrieve by max inner-product【9†L21-L29】. DPR (EMNLP 2020) showed dense retrieval outperforms BM25 by ~9–19% top-20 recall【9†L21-L29】. Training uses contrastive loss with in-batch negatives. Similar models include MonoBERT, SimCSE-Retrieval, ANCE【25†L59-L66】, etc.
- **Late-interaction (multi-vector) models:** ColBERT (SIGIR 2020) encodes query/doc into token embeddings and matches via max-sim per token【19†L18-L26】. It retains fine-grained matching like cross-encoders while enabling offline indexing【19†L18-L26】, yielding effectiveness near BERT re-rankers but with much lower latency. Variants (COIL, ColBERTv2) optimize efficiency.  
- **Late-ranking (cross-encoder):** These compute relevance by jointly encoding query and doc (e.g. BERT) but are expensive for large corpora. Used only to re-rank top candidates. E.g. T5-based rerankers (MonoT5) or BERT re-rank on top-1000.  
- **Generative retrieval:** New “docid generation” models (GENRE) output document identifiers directly (mostly in domain corpora). CLEVER【45†L50-L59】 tackles dynamic corpora with incremental encoding.  
- **Hybrid retrieval:** Combining sparse + dense (e.g., sparse+ANN index) yields robust performance across tasks【29†L61-L69】. Some systems fuse BM25 with DPR/ANCE, or use ensemble of retrievers.  
- **Multi-stage pipelines:** Common pipelines first retrieve ~1000 candidates (with BM25 or dense retriever) then re-rank or refine with cross-encoders or query reformulation. Methods like DocT5Query expand documents with synthetic queries to improve retrieval.

## Training Methods

- **Contrastive learning:** The standard for dual encoders. Positive query–doc pairs (from QA or captions) vs negatives (in-batch or sampled) use InfoNCE loss.  
- **In-batch and cross-batch negatives:** DPR uses other queries’ positives as negatives. RocketQA (NAACL 2021) introduced *cross-batch negatives* to increase negative pool, improving training【42†L153-L162】.  
- **Hard negatives and denoising:** Hard negatives (top retrieval misses) make training realistic. RocketQA’s *denoised hard negatives* remove false-negatives from BM25 top-K【42†L153-L162】. ANCE (ArXiv 2020) continually updates an ANN index to sample strong negatives【25†L59-L66】.  
- **Distillation:** Learning from a strong teacher. RocketQA and follow-ups use a cross-encoder teacher to label unlabeled data (pseudo-labeling)【42†L153-L162】. *Listwise distillation* (Cadet 2025) uses teacher scores rather than binary labels, improving over InfoNCE alone【43†L43-L52】【43†L79-L88】.  
- **Synthetic queries/data augmentation:** Generating queries via LLMs or templates provides training data. Cadet also shows mixing query types (questions, keywords, claims) yields robust retrievers【43†L87-L96】. Other works use query/document dropout, paraphrasing, or translation (for multilingual).  
- **Unsupervised / pretraining:** Contriever (2022) trains on unlabelled text by sampling spans from same document as positives【27†L62-L70】. It outperforms BM25 on many BEIR tasks in an unsupervised setting. ICT/MLM pretraining (ORQA 2019) similarly improved dense retrieval by clever proxy tasks.  
- **Continual and lifelong learning:** As corpora evolve, continual retraining is needed. CLEVER (CIKM 2023) addresses adding new docs to generative retrievers【45†L50-L59】. Other works explore memory components or streaming updates to maintain performance without full retraining.  
- **Distillation to smaller models:** Knowledge distillation (e.g. RocketQA’s cross-encoder distill) or quantization (Q8-BERT retrievers) makes deployment efficient.  

## Datasets and Benchmarks

- **MS MARCO (passage and doc)** – Large-scale, industry-provided (Bing logs) QA/retrieval dataset (8.8M passages) for training and evaluation of passage ranking (metrics: MRR@10, nDCG@10). Standard in IR/QA.  
- **Natural Questions, TriviaQA, HotpotQA** – open-domain QA sets with real questions and annotated answers (Wikipedia-based). Often used for end-to-end RAG evaluation (EM, F1).  
- **TREC Deep Learning** – QA/Retrieval tracks (2019–2020) based on MARCO with official test sets (judged relevance). Metrics: MRR@10, nDCG@10, recall@k.  
- **BEIR** – Benchmark of 18 diverse test collections across domains (finance, bio, news, QA, etc.) for zero-shot retrieval【29†L61-L69】. Includes dense (MS MARCO), sparse (FiQA, TREC COVID), CNN/DM summarization, etc. BEIR showed BM25 robust and late-interaction models top performance【29†L61-L69】, highlighting room for improvement in dense models.  
- **Domain-specific:** Benchmarks like BioASQ (biomedical QA), CQADupStack, Robust04, TREC-COVID, etc., test retrieval in narrow domains.  
- **Conversational retrieval:** Datasets like QReCC, TopiOCQA, and TREC CAsT (Conversation QA) require handling query context/history. They use metrics like Recall@k and often MRR/nDCG.  
- **Multilingual retrieval:** Mr. TyDi (11 languages) tests monolingual dense retrieval【51†L51-L60】; MIRACL (18 languages) covers diverse IR tasks; MIRACL demonstrates dense retrievers struggle without adaptation (mDPR much lower than BM25【51†L51-L60】). X-QuAD, MLQA etc. for QA tasks.  
- **Multimodal retrieval:** Emerging benchmarks require retrieving images or passages based on multimodal queries. MMDocIR (EMNLP 2025) offers page-level and layout element retrieval on document images【33†L53-L62】. RAVENEA (ICLR 2026) adds culture-specific VQA and captioning tasks with retrieval【34†L23-L32】【34†L40-L48】. COCO, Flickr30k for caption-image retrieval.  
- **Synthetic and LLM-generated data:** New benchmarks (LoCoMo for long dialogue memory【40†L95-L104】) simulate very long interaction contexts to test memory/RAG mechanisms. M-BEIR extends BEIR to multimodal IR【35†L64-L67】.

## Retrieval-Augmented Agents (RAG & Agentic IR)

- **RAG (Retrieval-Augmented Generation):** Introduced by Lewis et al. (2020)【53†L65-L73】, RAG models combine a seq2seq LLM (like BART) with a retriever over a knowledge base. Retrieved passages augment the prompt at each generation step. RAG set new SOTA on open-domain QA and produced more factual text than LLM alone【53†L65-L73】【53†L75-L77】. Two variants (same passages vs token-wise) were proposed.  
- **ReAct (Reaction-based chain-of-thought):** Yao et al. (2022) integrate symbolic actions (like knowledge retrieval API calls) into LLM reasoning. The agent alternates between “thought” (chain-of-thought) and “action” (external tool query) steps, enabling dynamic information retrieval during generation.  
- **Tool-using agents:** Systems like AutoGPT, BabyAGI, or frameworks (LangChain agents) treat retrieval as a tool. The agent may plan a query, call a search API, incorporate results, and repeat. For example, an “IR agent” within a multi-agent system can plan search strategies or navigate documents.  
- **Agentic IR paradigms:** Recent surveys (Wang et al. 2024【13†L281-L290】, Singh et al. 2025【48†L53-L62】) define *Agentic IR/RAG* where an AI agent with memory, planning, and tool use actively manages retrieval to achieve an information goal. Wang et al. frame agentic IR as a state transition process beyond static item retrieval【13†L281-L290】. Singh et al. categorize agentic RAG by number of agents, autonomy, and workflows【48†L53-L62】.  
- **Examples and frameworks:** Commercial systems like ChatGPT (with browsing/wiki plug-ins) and Bing Chat implement retrieval-augmented Q&A. Open-source toolkits (LangChain, LlamaIndex) let developers build RAG agents. Domain-specific: MedPaLM’s Retrieval-Augmented approach (2019) for biomedical QA; End-to-end agent systems for tasks (e.g. corporate knowledge assistant) use RAG style pipelines.

## Post-Retrieval Processing

- **Re-ranking:** The top-k results from the retriever are often re-ranked by a heavier model. Cross-encoders (BERT/BART) fine-tuned on relevance (MonoT5【53†L65-L73】, monoBERT) score query-doc pairs to refine ranking. Late-interaction models like ColBERT effectively *are* re-rankers when applied to small candidate sets.  
- **Answer generation / summarization:** In open-domain QA, a reader model (extractive or generative) consumes retrieved passages to produce an answer. RAG’s generative output can be seen as an abstractive answer. Studies like Gallipoli et al. (EDBT 2025) examine adding a summarization step after RAG: they find cascading an LLM summary on RAG answers gives marginal benefit【37†L25-L33】【37†L79-L88】.  
- **Evidence aggregation:** Multi-hop QA or complex queries may require iterating retrieval and reasoning (e.g. retrieve evidence, answer sub-question, refine query). Graph-based or chain-of-thought methods (e.g. ReMo, ReAct) fall here.  
- **Filtering and citation:** Some systems post-process to improve factuality (e.g. fact-check retrieved info) or to cite sources from the retrieved docs.  

## Context and Memory Management

- **Conversational context:** In dialogue or research queries, the system maintains the user’s long history. Approaches include concatenating chat history (short-term memory) or retrieving relevant past interactions from a memory store【40†L74-L83】. Retrieval over the dialogue history can give context.  
- **Memory modules:** Emerging architectures equip agents with *long-term memory* (persisting facts/experiences). For LLM agents, papers propose semantic memories (knowledge facts) and episodic memories (conversation logs)【40†L119-L128】. For example, Xu et al. (2025) propose A-Mem: a semantic memory graph allowing updates. RAG itself acts as a form of episodic memory by storing external knowledge.  
- **Memory-augmented inference:** Agents might offload older context to a database and retrieve on demand【40†L95-L104】. “Reflexion” (Shinn et al. 2023) and “ExpeL” (Zhao et al. 2024) let agents learn via feedback stored in memory. The recent study by Terranova et al. (2025) finds smaller models benefit more from RAG (semantic memory), while larger models profit from complex memory (episodic / planning)【40†L99-L107】.  

## System Design and Pipelines

- **Indexing and chunking:** Large corpora (documents, web) are split into passages/chunks before embedding. Choice of chunk size balances retrieval relevance vs index size. Vector indexes (FAISS, Annoy, HNSW) enable efficient nearest-neighbor search.  
- **Hybrid pipelines:** Many systems combine sparse and dense retrieval. E.g. first use BM25 to retrieve candidates, then re-rank with a dense model (or vice versa). This can mitigate domain shifts (BM25 is robust OOD【29†L61-L69】).  
- **Multi-stage retrieval:** Typical pipeline: (1) retrieve ~100 candidates via fast method; (2) re-rank top-k with stronger model; (3) (optional) answer generation/summarization. Some setups insert additional steps (e.g. query reformulation, feedback loop).  
- **Distributed search:** Open-source systems (ElasticSearch with BM25; Milvus, Pinecone, Weaviate for vectors) support large-scale retrieval. They often allow hybrid queries and support multi-modal (e.g. Elastic now supports “dense vectors”).  
- **Retrieval for agents:** For agentic RAG, architectures include single-agent or multi-agent systems where agents hand off retrieval tasks. The agent’s **profile** (role/persona), **planner**, and **action** modules are orchestrated to perform search as part of a broader task【13†L281-L290】【13†L317-L326】.  

## Evaluation Metrics and Results

Common metrics include:
- **Recall@K:** Fraction of queries whose gold doc is in top-K. Used in QA retrieval. 
- **MRR@K (Mean Reciprocal Rank):** Useful for ranking tasks with one correct answer. DPR reported +9–19% MRR@20 over BM25【9†L21-L29】. 
- **nDCG@K:** Graded relevance, common in TREC. 
- **Precision@K, MAP:** Especially in multi-relevant-item settings. 
- **End-to-end QA F1/EM:** For retrieval+reader pipelines (HotpotQA etc). 
Empirical comparisons (Table 1) show dense models often exceed BM25 on in-domain data, but lag OOD (BEIR)【29†L61-L69】. Late-interaction models and rerankers yield top results but at greater latency【19†L30-L34】【29†L61-L69】. Contriever and SPLADE respectively highlight unsupervised and sparse training alternatives【27†L62-L70】【31†L59-L68】. RAG systems (retriever+LLM) dramatically improve answer accuracy on QA tasks, with tradeoff of compute. 

**Table 1.** *Sample of recent retrieval models (English).* 

| Model / Paper         | Year | Venue          | Type       | Main Innovation                  | Public Code          |
|-----------------------|------|----------------|------------|----------------------------------|----------------------|
| DPR【9†L21-L29】      | 2020 | EMNLP          | Dense, dual-encoder | BERT-based dual enc. for QA     | [GitHub](https://github.com/facebookresearch/DPR) |
| ColBERT【19†L18-L26】  | 2020 | SIGIR          | Late-interaction      | Token-wise embeddings + maxsim   | [GitHub](https://github.com/stanford-futuredata/ColBERT) |
| ANCE【25†L59-L66】     | 2020 | arXiv          | Dense, dual           | ANN hard-negative mining         | [ArXiv](https://arxiv.org/abs/2007.00808) |
| RocketQA【42†L153-L162】| 2021 | NAACL          | Dense, dual           | Cross-batch negs, hard-neg denoise, X-encoder distill | [Paper](https://aclanthology.org/2021.naacl-main.466/) |
| Contriever【27†L62-L70】| 2021 | arXiv/TACL     | Dense, unsupervised   | Contrastive pretraining w/o labels| [GitHub](https://github.com/facebookresearch/contriever) |
| SPLADE【31†L53-L61】   | 2021 | ArXiv          | Sparse (learned)      | Sparse-expansion + L1 reg        | [GitHub](https://github.com/naver/splade) |
| RAG【53†L65-L73】      | 2020 | NeurIPS        | Retrieval+Gen (seq2seq) | BART + dense retriever for QA   | [Code](https://github.com/huggingface/transformers/tree/main/examples/research_projects/rag) |
| ColBERTv2            | 2022 | arXiv          | Late-interaction      | Lighter GPU footprint vs ColBERT | [ArXiv](https://arxiv.org/abs/2207.07567) |
| M-BEIR (multimodal)  | 2023 | *in prep.*     | Benchmarks            | Extensions to BEIR, vision+text   | –                    |
| MMDocIR【33†L53-L62】  | 2025 | EMNLP (accepted)| Multimodal IR        | Page- & layout-level retrieval   | [Data](https://mmdocrag.github.io) |
| RAVENEA【34†L23-L32】  | 2026 | ICLR (Poster)   | Multimodal RAG       | Cultural VQA+captioning with RAG | [Data](https://arxiv.org/abs/2511.09439) |

*(Models without code links may share implementations in popular libraries.)*

## Open-Source and Commercial Systems

- **Frameworks:** *Haystack* (Python) and *LlamaIndex* (formerly GPT-Index) offer retrieval pipelines with pluggable backends. *LangChain* provides agent and RAG orchestration for LLM apps. Vector DBs (Milvus, Pinecone, Weaviate) are used to index embeddings at scale.  
- **Open models:** Embedding models like OpenAI’s Ada, Cohere, Meta’s open LLaMA embeddings, or specialized BERT variants (Mistral, GTE, Arctic) serve as retrievers. Open-source codebases exist (e.g. HuggingFace Transformers, FAISS indexing).  
- **Commercial agents:** *ChatGPT+Plugins*, *Bing Chat*, *Perplexity*, *You.com*, *Kagi* implement RAG-like search (often combining web search with their own models). Enterprise products (Lucidworks Fusion, IBM Watson Discovery) offer retrieval plus analytics.  
- **Agent toolkits:** *AutoGPT*, *AgentGPT* aim to automate task workflows using plugins including search. These often rely on the retrieval and summarization building blocks.  
- **Evaluations in deployment:** Some companies report improved accuracy/factuality with RAG; e.g. Google’s AI (Bard) uses RAG to ground answers, Microsoft Copilot uses Bing search backend.

## Open Problems and Future Directions

- **Evaluation & benchmarks:** How to fairly evaluate agents that combine tools, memory, and retrieval? Established IR metrics (nDCG, recall) may not capture end-to-end QA quality. Benchmarks for agentic scenarios are nascent.  
- **Scalability:** Dense retrieval at web scale requires efficient quantization and indexing. Continual learning for dynamic corpora (CLEVER【45†L50-L59】) is just emerging.  
- **Multi-hop and compositional queries:** Current retrievers struggle with complex queries requiring reasoning. Agents (ReAct, RAG chains) are a direction, but formal methods and benchmarks are needed.  
- **Multimodal and multilingual RAG:** While benchmarks exist, robust models that handle images, text, audio, etc., in RAG pipelines are early-stage. RAVENEA【34†L23-L32】 shows gains from retrieval augmentation in vision tasks, but coverage is limited.  
- **Bias and reliability:** Ensuring retrieved info is unbiased and accurate is critical. RAG can introduce outdated or incorrect facts if retrieval sources aren’t vetted.  
- **Memory and forgetting:** How to design memory systems that allow LLMs to update their knowledge (lifelong learning) without retraining from scratch remains open【40†L83-L93】【45†L50-L59】.  
- **User interaction:** Agentic IR envisions active querying and clarification dialog. Effective strategies for query clarification or navigation through search results are being explored (e.g. query reformulation RL).  

Overall, research in deep retrieval and RAG is rapidly evolving. Recent surveys highlight the shift to agentic, tool-augmented paradigms【13†L281-L290】【48†L53-L62】. By combining advanced retrievers (dense, late-interaction) with large language models and memory, next-generation search systems aim to become interactive research assistants. This review has catalogued key models, methods, and evaluations to guide further exploration.

