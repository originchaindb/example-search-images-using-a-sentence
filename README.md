# Search images using a sentence

**Sports merchandise** · [Watch the animated Workbench lesson](https://originchaindb.com/university/#3502) · [Market Store](https://originchaindb.com/university/animated/market-store/index.html#search-images-using-a-sentence)

**Can words find a picture of a ball?** A shopper types orange basketball. A shared embedding model can put that phrase and the catalogue images on the same map, even when the file names are just letters.

The Python project encodes each picture once, then encodes your words with the matching text model. OriginChainDB compares the vectors and returns picture labels.

## Get the project

Use Python 3.12. The included sample is fictional. You can start with the offline preview without credentials.

```sh
git clone https://github.com/originchaindb/example-search-images-using-a-sentence.git
cd example-search-images-using-a-sentence
python3 -m venv .venv
source .venv/bin/activate
python run.py --check
```

On Windows activate the environment with `.venv\Scripts\Activate.ps1`. The preview uses SQLite in memory. For the actual OriginChainDB exercise, continue below.

## Sample data

The editable input is [sample.json](sample.json). Each row has a unique `id`.

| id | sport | colour |
| --- | --- | --- |
| A | Football | White |
| B | Tennis | Green |
| C | Basketball | Orange |

## Connect OriginChainDB

1. Create or choose a **development** database in [OriginChainDB](https://originchaindb.com/). Open **Connect** and copy its complete HTTPS database URL. Use a database access token that can create, insert into and read the sample table. Leave production data out of the exercise.
2. In a Bash or Zsh terminal, install the [Python SDK](https://github.com/originchaindb/originchaindb-python) and set the connection for this session. Paste the token at the hidden prompt. Keep it out of files and source control.

```sh
python -m pip install -r requirements.txt
export OC_URL='https://replace-with-the-database-address-from-Connect'
printf 'Database token > '
read -rs OC_TOKEN
echo
export OC_TOKEN
python run.py --live --load --check
```

3. The first load creates `unishop.equipment` and inserts the sample. Rerun with `python run.py --live --check` to read it without loading again. If a load fails partway, inspect that table first and start the exercise in a fresh sandbox. The script never drops an existing table.
4. To follow along in Workbench instead, open SQL and run [workbench.sql](workbench.sql) one statement at a time. Skip CREATE and INSERT if the sample already exists.

## Read the results

### 1. Inspect the data

```sql
SELECT id, sport
FROM unishop.equipment
ORDER BY id;
```

Read the three labels and sports. Treat this list as an answer key for checking the search.

### 2. Answer the question

```sql
SELECT id, sport
FROM unishop.equipment
WHERE colour = 'Orange';
```

Verify the orange item. C is the basketball we hope to find. Compare that label with the first result printed by the project.

```json
[
  {
    "id": "C",
    "sport": "Basketball"
  }
]
```

[expected.json](expected.json) contains both results captured on OriginChainDB. The check compares row values and counts without requiring a particular display order.

## Take it further

Use `python explore.py a green tennis ball`. The text and image encoders share a vector space. The search receives the text vector, without using the sport labels.

![A](images/A.png) ![B](images/B.png) ![C](images/C.png)

The sample images are original synthetic drawings. The script encodes the three bundled pictures and writes a vector per picture to the practice table. Use only a disposable development database.

Install local inference with `python -m pip install -r model-requirements.txt`. On first use, the project downloads pinned public ONNX weights from Hugging Face. Computation runs locally on the CPU without a model API key. The sample database receives the records and, for image search, the derived vectors. Treat generated language as a draft and compare it to the original source. See the [CLIP model](https://huggingface.co/Xenova/clip-vit-base-patch32) and [FLAN-T5 model](https://huggingface.co/Xenova/flan-t5-small) for model details.

After the connected sample run, leave the environment variables set and run `python explore.py`.

## Try a change

Try describing the shape without the colour. See if the order changes when you remove a strong clue.

Edit a local copy of `sample.json` and run `python run.py`. Leave off `--check` when you change the input. For a new connected run, use a fresh development database. Clear the terminal variables when you finish with `unset OC_TOKEN OC_URL`.
