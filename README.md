# Presidential Speech Prediction with Fine-Tuned LLMs

Given the last six sentences of a presidential speech, can a model predict what the President
says next?

The idea came from prediction markets like [Kalshi](https://kalshi.com), where people trade on
whether the President will say certain words in a speech. I ended up focusing on the modeling
question itself: how well a small fine-tuned model can learn one speaker's topics and style.

I built the whole pipeline myself:
- a scraper for the American Presidency Project
- LoRA fine-tuning of Qwen3-0.6B on speeches from before 2025
- a retrieval (RAG) index of past remarks
- an evaluation on 200 speeches from 2025 that none of the models saw in training. It compares
  the fine-tuned model with the base model and GPT-4o.

## Results

| Model | LLM judge: topic (1–5) | LLM judge: style (1–5) | Embedding similarity | METEOR |
|---|---|---|---|---|
| Base Qwen3-0.6B | 1.78 | 2.81 | 0.284 | 0.100 |
| **Fine-tuned Qwen3-0.6B** | **2.16** | **3.09** | **0.329** | **0.110** |
| GPT-4o | 2.68 | 3.53 | 0.353 | 0.155 |

Scores are averages over the 200 held-out 2025 speeches.

- **Fine-tuning improved every metric.** The LLM judge rated the fine-tuned model's predictions
  21% better on topic (whether the prediction covers what the President actually talked about
  next) and 10% better on style. When the judge scored the two models differently, the
  fine-tuned model won 73% of the time.
- **It closed about 40% of the gap to GPT-4o** on the judge's scores, with a 0.6B-parameter
  model trained on 4,000 examples.
- **Retrieval didn't help.** Adding the two most similar past remarks to the prompt didn't
  improve either model. The retrieved passages seem to pull the model toward past topics instead
  of what comes next in the speech.

### Example

From a speech on February 20, 2025. The excerpt the models saw ends:

> …So, when I came in, the first thing I said is: Any BRICS state that even mentions the
> destruction of the dollar will be charged a 150 percent tariff. And we don't want your goods.

**What the President actually said next**

> We don't want to partake. (Applause.) And the BRICS states just broke up. I don't know what
> the hell happened to them. We haven't heard from the BRICS states lately.

**Fine-tuned Qwen3-0.6B**

> And we don't want your services. But if you say anything like that, we'll charge you a 150
> percent tariff. That's not fair. It's unfair.

**GPT-4o**

> And let me tell you, folks, it worked like a charm. They backed off real quick because they
> know we mean business. We're putting America first, and we're not going to let anyone take
> advantage of us anymore. […]

**Base Qwen3-0.6B**

> We can also work on improving our infrastructure and supporting education for all citizens.
> And finally, let's remember that every dollar spent should serve the people, not the economy.

The base model tends to drift into generic political language, regardless of what the speech
was about. The fine-tuned model stays on the excerpt's topic in the President's speaking style.
GPT-4o writes the most fluent continuations.

## Pipeline

```
American Presidency Project ──► scraper ──► cleaned speech corpus
                                                 │
                     ┌───────────────────────────┴───────────────────────────┐
                     ▼                                                       ▼
   6-sentence → 4-sentence training pairs               67K 6-sentence passages, embedded
   (speeches before 2025)                               with OpenAI text-embedding-3-small
                     │                                         and indexed in FAISS
                     ▼                                                       │
        LoRA fine-tuning of Qwen3-0.6B         top-2 similar past remarks (RAG ablation)
                     │                                                       │
                     └──────────────► evaluation on 200 held-out ◄───────────┘
                                      2025 speeches
```

### 1. Data collection: [`scraper/`](scraper)
- [`scrape_urls.py`](scraper/scrape_urls.py) crawls the
  [American Presidency Project](https://www.presidency.ucsb.edu/) and collects document links
  for 14 presidencies, from Eisenhower to Trump's second term. That's over 122,000 links, saved
  in [`presidential_speech_links/`](scraper/presidential_speech_links).
- [`gather_content.py`](scraper/gather_content.py) downloads each document asynchronously, with
  retries and checkpointing so a long crawl can resume.

### 2. Cleaning: [`data_processing/data_cleaning.ipynb`](data_processing/data_cleaning.ipynb)
- Parses each document's date, title, speaker and text, and merges the results into one CSV
  with term, year and month columns.

### 3. Fine-tuning: [`finetuning/qwen_finetuning.ipynb`](finetuning/qwen_finetuning.ipynb)
- Builds sliding-window pairs, each made of 6 context sentences and the next 4, and samples
  4,000 pairs from speeches before 2025.
- Trains LoRA on **Qwen3-0.6B**:
  - rank 64 and alpha 16, on all attention and MLP projections
  - learning rate 2e-4, 1 epoch, effective batch size 2
- Published to Hugging Face:
  [`jake-the-snake/Qwen-3-0.6B-President-Speech-Prediction`](https://huggingface.co/jake-the-snake/Qwen-3-0.6B-President-Speech-Prediction).
- An earlier run fine-tuned **Qwen3-32B**
  ([`jake-the-snake/Qwen-3-32B-President-Speech-Prediction`](https://huggingface.co/jake-the-snake/Qwen-3-32B-President-Speech-Prediction)).
  A single prediction took over 20 minutes on an A100, so I moved to the 0.6B model.

### 4. Retrieval: [`rag/`](rag)
- Splits speeches from before 2025 into 6-sentence passages (about 67,000), embeds them with
  OpenAI's `text-embedding-3-small`, and indexes them in FAISS.
- At inference time, the two passages most similar to the excerpt are added to the prompt.

### 5. Evaluation: [`evaluation/rerun_fair_comparison.ipynb`](evaluation/rerun_fair_comparison.ipynb)
- **Test set:** 200 excerpts sampled (seed 42) from 2025 speeches. Training and retrieval use
  only speeches from before 2025, so nothing from the test set leaks in.
- **Five setups:**
  - base Qwen3-0.6B, with and without retrieval
  - fine-tuned Qwen3-0.6B, with and without retrieval
  - GPT-4o
- **Prompts:**
  - The base model runs through Qwen3's chat template with thinking mode off, so it answers
    directly.
  - The fine-tuned model uses its training prompt format.
- **Metrics:**
  - **LLM judge** (`gpt-4o-mini`): rates each prediction from 1 to 5 on topic and on style.
    It never sees which model wrote the prediction.
  - **Embedding similarity:** cosine similarity between the prediction and the real
    continuation.
  - **METEOR:** word overlap with the real continuation. Each output is cut to its first four
    sentences, so longer outputs don't get extra credit.
  - **Format checks:** empty outputs, reasoning text instead of a continuation, and leaked
    prompt headers.

The notebook runs end to end on one Colab GPU in about an hour and costs a few dollars in
OpenAI usage.

## Repo structure

```
scraper/            American Presidency Project crawler and the collected document links
data_processing/    parsing and cleaning the scraped speeches into a CSV
finetuning/         LoRA fine-tuning of Qwen3-0.6B, and base-model inference from the pilot
rag/                chunking, OpenAI embeddings, and the FAISS index
evaluation/         the 200-example evaluation, plus notebooks from an earlier 20-example pilot
results/            test set, every model's outputs, per-example scores, and the summary table
results/original/   outputs and METEOR scores from the 20-example pilot
```

## Running it

The notebooks were written for Google Colab with a GPU (an A100 for fine-tuning) and read data
from Google Drive, so file paths may need adjusting.

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=...   # embeddings, GPT-4o, and the LLM judge
```

1. Collect links with `python scraper/scrape_urls.py`, then download the documents with
   `python scraper/gather_content.py`.
2. Clean the corpus with `data_processing/data_cleaning.ipynb`.
3. Fine-tune with `finetuning/qwen_finetuning.ipynb`, or use the published adapter.
4. Run `evaluation/rerun_fair_comparison.ipynb`. It builds the test set and the retrieval
   index, generates predictions from all five setups, and scores them. In Colab, add your
   OpenAI key as a secret named `OPENAI_API_KEY`.

The scraped speech text (about 1 GB) and the embeddings aren't included. Rebuild them with the
scraper, or download documents directly from the
[American Presidency Project](https://www.presidency.ucsb.edu/).

## Acknowledgements

Speech data comes from the [American Presidency Project](https://www.presidency.ucsb.edu/) at
UC Santa Barbara.
