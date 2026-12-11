# Commons Face Finder

Script da riga di comando per trovare, in una categoria di [Wikimedia Commons](https://commons.wikimedia.org) (sottocategorie incluse), le foto in cui compare **il proprio volto**, a partire da una o più foto di riferimento. Il risultato è una pagina in wikitesto (galleria + elenco link) da usare con [Cat-a-lot](https://commons.wikimedia.org/wiki/Help:Gadget-Cat-a-lot) per categorizzare le foto in blocco, per esempio nella propria categoria personale.

Il riconoscimento usa [InsightFace](https://github.com/deepinsight/insightface) (modello `buffalo_l`) via ONNX Runtime, con accelerazione GPU NVIDIA (CUDA) se disponibile.

## Come funziona

1. Indicizza la categoria indicata e le sue sottocategorie tramite l'API di Commons (solo file immagine).
2. Calcola l'embedding del volto di ogni foto di riferimento (se c'è più di un volto, usa il più grande).
3. Scarica in parallelo le miniature dei file (1280 px) e le analizza **in memoria**, senza salvarle su disco.
4. Per ogni file tiene la somiglianza migliore (coseno) fra tutti i volti trovati e tutti i riferimenti.
5. Scrive la sandbox in wikitesto con i file sopra soglia, ordinati dal più simile.

Lo stato è salvato per categoria: l'analisi può essere interrotta (Ctrl+C) e ripresa, e la soglia si può cambiare senza rianalizzare nulla.

## Requisiti

- Python 3.10 o superiore (testato con 3.14 e InsightFace 2.1)
- Per usare la GPU: scheda NVIDIA con driver aggiornati e `onnxruntime-gpu`
- Connessione a Internet (API e miniature di Commons, e download del modello `buffalo_l` al primo avvio, circa 300 MB, salvato in `~/.insightface/models`)

Testato su Windows 11 con RTX 3080 Ti Laptop. Su Linux dovrebbe funzionare allo stesso modo. Su macOS sostituisci `onnxruntime-gpu` con `onnxruntime` e adatta la lista dei provider in `init_face_app()` (per esempio `CoreMLExecutionProvider`).

## Installazione

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Per verificare che tutto sia a posto (librerie, GPU, modello):

```powershell
python check_env.py
```

Se la riga "GPU (CUDA)" non dice OK, vedi "Problemi comuni".

Note:

- **NON installare insieme `onnxruntime` e `onnxruntime-gpu`**: se per sbaglio ci sono entrambi, disinstalla `onnxruntime` e reinstalla `onnxruntime-gpu`. Senza GPU NVIDIA usa solo `onnxruntime` (in `requirements.txt` c'è la riga da cambiare).
- Con versioni vecchie di InsightFace (0.7.x) servivano Python < 3.13, `numpy<2` e un compilatore C++ (Microsoft C++ Build Tools su Windows). Con la 2.x non serve più.

## Configurazione

Commons richiede uno User-Agent con un contatto. Imposta la variabile d'ambiente `COMMONS_CONTACT` con il tuo utente Commons o la tua email:

```powershell
$env:COMMONS_CONTACT = "User:TuoNome"      # PowerShell
```

```bash
export COMMONS_CONTACT="User:TuoNome"      # Linux/macOS
```

In alternativa modifica la costante `CONTACT` in cima a `face.py`. Finché non è impostato, lo script si ferma.

## Foto di riferimento

Ogni immagine in `refs/` (jpg, png, webp, bmp) diventa un riferimento. Puoi anche far scaricare file da Commons:

```powershell
python face.py "Nome categoria" --ref-commons "File:Foto uno.jpg" "File:Foto due.jpg"
```

Consigli:

- Usa foto frontali e nitide, **con una sola persona** (o ritagliate sul tuo volto). Se il riferimento contiene più volti viene scelto il più grande, che potrebbe non essere il tuo.
- Dopo ogni avvio controlla i ritagli salvati in `ref_check/`: devono essere il tuo volto.
- Pochi riferimenti buoni (3-5, con aspetto diverso) funzionano meglio di molti mediocri.

## Uso

```powershell
python face.py "Wikimedia Hackathon 2026"
python face.py "Category:Wikimedia Hackathon 2026" --depth -1
python face.py "Nome categoria" --threshold 0.40
```

Il nome della categoria va messo prima delle opzioni.

| Opzione | Descrizione |
| --- | --- |
| `category` | Nome della categoria, con o senza `Category:` |
| `--depth N` | Profondità massima delle sottocategorie (default 4; `-1` = fino in fondo) |
| `--threshold X` | Soglia di similarità (default 0.48) |
| `--ref-commons FILE [FILE ...]` | File di Commons da scaricare in `refs/` e usare come riferimento |
| `--refresh` | Rifà l'indicizzazione della categoria (ignora `files.json`) |
| `--restart` | Ignora i risultati salvati e rianalizza tutto |

### Quando serve `--restart`

- **Categoria nuova**: mai, parte da zero e usa tutti i riferimenti presenti in `refs/`.
- **Categoria già analizzata** dopo aver aggiunto o tolto riferimenti: sì, perché i risultati salvati sono calcolati con i riferimenti di allora.
- **Solo cambio di soglia**: no, basta rilanciare con la nuova `--threshold`.

### Profondità illimitata

Con `--depth -1` l'albero può contenere migliaia di file. Durante l'indicizzazione la barra mostra il totale trovato finora: se è troppo, interrompi e riparti con una profondità limitata. Un'indicizzazione interrotta non viene salvata, l'analisi sì.

## Output

Per ogni categoria viene creata `work/<categoria>/`:

| File | Contenuto |
| --- | --- |
| `files.json` | Elenco dei file indicizzati (cache) |
| `state.json` | Similarità calcolata per ogni file; permette di riprendere e di cambiare soglia |
| `cat_a_lot_sandbox.wiki` | Galleria e elenco link, ordinati per similarità |

### Con Cat-a-lot

1. Abilita il gadget Cat-a-lot nelle preferenze di Commons (Accessori).
2. Crea una pagina sandbox (per esempio `User:TuoNome/sandbox`) e incolla il contenuto di `cat_a_lot_sandbox.wiki`. L'anteprima basta, non serve salvare.
3. **Controlla a occhio la galleria** e deseleziona i falsi positivi.
4. Usa Cat-a-lot per aggiungere la categoria ai file selezionati.

## Soglia

0.48 è un buon punto di partenza per `buffalo_l`, ma dipende dalle foto. Sotto la soglia compaiono più falsi positivi, sopra si perdono i volti di profilo, lontani o in gruppo. Dato che le similarità sono salvate, puoi provare più valori senza costi (`--threshold 0.38`) e decidere guardando la galleria.

## Prestazioni

Il collo di bottiglia è il download delle miniature, non la GPU. Alcune scelte che aiutano:

- Miniature a 1280 px: è una misura standard di Commons. Le misure non standard vengono arrotondate o limitate (errori 429) e rallentano molto.
- 3 download in parallelo (`DOWNLOAD_WORKERS`). Alzarlo aumenta il rischio di 429.
- Caricati solo i modelli di detection e recognition.

Ordine di grandezza: circa 2 secondi a file (circa 400 file in 12 minuti).

## Problemi comuni

- **Dopo il caricamento, un modello non usa `CUDAExecutionProvider`**: esegui prima `python check_env.py` per vedere quali provider sono disponibili e quali vengono usati. Poi verifica driver NVIDIA e che sia installato solo `onnxruntime-gpu`. Lo script principale stampa i provider in uso all'avvio.
- **Errori 429 / rallentamenti**: riduci `DOWNLOAD_WORKERS` o riprova più tardi. Lo script rispetta `Retry-After`.
- **Download falliti**: non vengono segnati come analizzati e sono ritentati alla prossima esecuzione.
- **`Nessun volto in ...: ignorato`**: la foto di riferimento non è adatta, usa una più frontale e nitida.
- **`FutureWarning: estimate is deprecated`**: viene da InsightFace, è innocuo.
- **`ModuleNotFoundError: No module named 'cv2'` (o altri moduli)**: la venv non è attiva. Attivala con `.\.venv\Scripts\Activate.ps1` (il prompt deve iniziare con `(.venv)`) e rilancia.

## Privacy e uso responsabile

Lo script è pensato per ritrovare **le proprie foto**. Gli embedding facciali sono dati biometrici: usa come riferimento solo il tuo volto, o quello di persone che hanno dato il consenso, nel rispetto della privacy e delle linee guida in merito. Gli embedding non vengono salvati su disco (solo le similarità per file); le foto di riferimento restano in `refs/` e i ritagli in `ref_check/`, entrambe escluse da Git. Rispetta le politiche di Wikimedia sull'uso delle API e sulla privacy dei soggetti ritratti.

Per ulteriori informazioni sulle limitazioni e sulle responsabilità relative all'utilizzo delle immagini di persone, consulta la pagina [Wikimedia Commons – Personality rights](https://commons.wikimedia.org/wiki/Commons:Personality_rights).

## Controllo periodico delle proprie foto

Oltre a ritrovare le proprie foto per categorizzarle, lo strumento si può usare al contrario: per sapere/monitorare **dove si compare**. È utile, per esempio, a chi non vuole essere associato per nome o per categoria alle foto, ma non ha problemi a comparire in quelle degli eventi: può tenere d'occhio le foto in cui appare e, se una non va bene, chiederne la rimozione con le procedure di Wikimedia Commons. Controllare e categorizzare sono due passaggi distinti. 

### Come si fa

1. Scegli categorie mirate, per esempio quelle degli eventi a cui hai partecipato. Non è pensato per scansionare tutta Commons. 
2. Primo controllo: `python face.py "Nome categoria"`. 
3. Controlli successivi: `python face.py "Nome categoria" --refresh`. Rifà l'indice e analizza solo i file aggiunti dopo l'ultima esecuzione. Se cambi i riferimenti serve `--restart`. 
4. Puoi pianificare il comando con l'Utilità di pianificazione di Windows o con cron, usando il Python della venv. 
5. Controlla i risultati a occhio: i falsi positivi sono possibili. La sandbox elenca sempre tutti i match, inclusi quelli già visti. Per vedere le miniature, puoi incollare il contenuto in una pagina di Commons usando solo l'anteprima, **senza salvare**: così non pubblichi nulla. 
6. Se trovi una foto che non vuoi sia pubblica, lo strumento non può fare nulla in autonomia: consulta le pagine di policy di Wikimedia Commons sui diritti della personalità e sulle persone identificabili, contatta chi ha caricato il file, modifica il wikitesto o apri una richiesta di cancellazione. 

### Cosa lo strumento non fa

- **Non scrive nulla su Commons**: usa solo richieste di lettura (API e miniature), senza login né credenziali.
- **Non identifica sconosciuti**: confronta i volti solo con le foto di riferimento fornite da chi lo usa. Non sa "chi è" una persona e non ha un database di volti.
- **Non conserva i volti altrui**: i volti rilevati nelle foto sono analizzati in memoria e scartati. Su disco restano solo i titoli dei file e il valore di somiglianza per ciascuno, non gli embedding.
- **Non pubblica risultati**: tutto resta sul computer di chi lo esegue, a meno che non decida di incollarlo in una pagina pubblica.
- **Non può impedire un uso improprio**: chiunque potrebbe usare come riferimento la foto di un'altra persona. Per questo il README chiede di usarlo solo per sé o con consenso, e il codice è aperto e breve, così chiunque può verificare cosa fa.

## Test

I test non richiedono GPU, connessione a Internet né il modello `buffalo_l`: le chiamate a Commons e InsightFace sono sostituite da oggetti finti. Coprono la normalizzazione dei nomi, l'indicizzazione delle categorie (paginazione, profondità, cache), i download paralleli, la decodifica delle immagini, la scelta del volto di riferimento e la sandbox in wikitesto.

```powershell
pip install -r requirements-dev.txt
pytest
ruff check .
```

Gli stessi controlli girano su GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) a ogni push e pull request, su Ubuntu e Windows con Python 3.10, 3.12 e 3.14.

## Struttura

```
face-recognition-wikimediacommons/
├── face.py              # Script principale: indicizzazione, download, riconoscimento, sandbox
├── check_env.py         # Verifica dell'ambiente (librerie, GPU, modello, inferenza)
├── requirements.txt     # Dipendenze Python
├── requirements-dev.txt # Dipendenze per test e CI (senza GPU né InsightFace)
├── pytest.ini           # Configurazione di pytest
├── ruff.toml            # Regole di lint (ruff)
├── tests/               # Test automatici (pytest), con Commons e InsightFace simulati
│   ├── conftest.py      # Stub di InsightFace e oggetti finti condivisi
│   ├── test_utils.py    # Nomi, file JSON, sandbox, sessione HTTP
│   ├── test_commons.py  # API, indicizzazione delle categorie, download
│   └── test_faces.py    # Decodifica immagini, volti e riferimenti
├── .github/workflows/
│   └── ci.yml           # GitHub Actions: lint e test su Ubuntu e Windows
├── LICENSE              # Testo della GNU GPL versione 3
├── CITATION.cff         # Metadati di citazione (Citation File Format)
├── codemeta.json        # Metadati del software (CodeMeta)
├── CODE_OF_CONDUCT.md   # Codice di condotta
├── README.md
├── refs/                # Foto di riferimento (non versionata)
├── ref_check/           # Ritagli dei volti di riferimento (non versionata)
└── work/<categoria>/    # Indice, stato e sandbox per categoria (non versionata)
```

## Strumenti correlati e tecnologie

- **[WikiVisage](https://wikivisage.toolforge.org/)** ([codice](https://github.com/DiFronzo/WikiVisage)): strumento su Toolforge, simile ma con scopo diverso e complementare. Parte da un elemento Wikidata e da una categoria, propone i volti di una persona con apprendimento attivo e conferma umana, e scrive su Commons le dichiarazioni «raffigura» (P180). WikiVisage è adatto a chi vuole arricchire i metadati di una persona che ha un elemento Wikidata. 
- **[InsightFace](https://github.com/deepinsight/insightface)**: rilevamento e riconoscimento dei volti (modello `buffalo_l`). 
- **[ONNX Runtime](https://onnxruntime.ai/)**: esecuzione dei modelli, con accelerazione GPU via CUDA. 
- **[OpenCV](https://opencv.org/)** (Open Source Computer Vision Library): decodifica e ridimensionamento delle immagini e salvataggio dei ritagli dei volti di riferimento. 

## Tecnologie e stato del progetto

<p align="left">
  <!-- Stato del progetto e licenza -->
  <a href="https://github.com/GioviPen/face-recognition-wikimediacommons/actions/workflows/ci.yml"><img src="https://github.com/GioviPen/face-recognition-wikimediacommons/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square" alt="CI Status"></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0--or--later-blue?style=flat-square" alt="Licenza GPL-3.0-or-later"></a>
  <a href="https://www.python.org/dev/peps/pep-0008/"><img src="https://img.shields.io/badge/code%20style-pep8-orange.svg?style=flat-square" alt="Code Style: PEP8"></a>
  <a href="https://archive.softwareheritage.org/browse/origin/?origin_url=https://github.com/GioviPen/face-recognition-wikimediacommons"><img src="https://archive.softwareheritage.org/badge/origin/https://github.com/GioviPen/face-recognition-wikimediacommons/" alt="SWH Origin"></a>
</p>

<p align="left">
  <!-- Linguaggio e runtime -->
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://onnxruntime.ai/"><img src="https://img.shields.io/badge/ONNX_Runtime-GPU-005ced?logo=onnx&logoColor=white" alt="ONNX Runtime"></a>
  <a href="https://developer.nvidia.com/cuda-toolkit"><img src="https://img.shields.io/badge/CUDA-accelerated-76b900?logo=nvidia&logoColor=white" alt="CUDA"></a>
</p>

<p align="left">
  <!-- Visione artificiale -->
  <a href="https://github.com/deepinsight/insightface"><img src="https://img.shields.io/badge/InsightFace-buffalo__l-5374ff" alt="InsightFace buffalo_l"></a>
  <img src="https://img.shields.io/badge/Face_embeddings-512d-blueviolet" alt="Face embeddings (512d)">
  <a href="https://opencv.org/"><img src="https://img.shields.io/badge/OpenCV-image_processing-5c3ee8?logo=opencv&logoColor=white" alt="OpenCV"></a>
</p>

<p align="left">
  <!-- Wikimedia -->
  <a href="https://commons.wikimedia.org/w/api.php"><img src="https://img.shields.io/badge/Wikimedia_Commons-API-3366cc?logo=wikimedia-commons&logoColor=white" alt="Wikimedia Commons API"></a>
  <a href="https://commons.wikimedia.org/wiki/Help:Gadget-Cat-a-lot"><img src="https://img.shields.io/badge/Cat--a--lot-gadget-3366cc" alt="Cat-a-lot"></a>
</p>

<p align="left">
  <!-- CI e test -->
  <a href="https://github.com/GioviPen/face-recognition-wikimediacommons/actions"><img src="https://img.shields.io/badge/GitHub_Actions-CI-2088FF?logo=githubactions&logoColor=white" alt="GitHub Actions"></a>
  <a href="https://docs.pytest.org/"><img src="https://img.shields.io/badge/pytest-tests-0A9EDC?logo=pytest&logoColor=white" alt="pytest"></a>
  <a href="https://docs.astral.sh/ruff/"><img src="https://img.shields.io/badge/ruff-lint-d7ff64?logo=ruff&logoColor=black" alt="Ruff"></a>
</p>

## Licenza e crediti

Basato su uno script originale per macOS ricevuto da Ferdi2005, adattato a Windows/CUDA e riscritto (anche con l'aiuto di LLMs). 
Questo progetto è distribuito con licenza GNU GPL versione 3 o, a tua scelta, qualsiasi versione successiva (GPL-3.0-or-later; testo in `LICENSE`). 
Il codice di InsightFace è sotto licenza MIT, ma i modelli pre-addestrati (compreso `buffalo_l`) sono distribuiti per uso di ricerca non commerciale: verifica le condizioni prima di usarli in altri contesti.

## Citazione

Se usi questo software in un lavoro di ricerca, puoi citarlo usando i metadati in [`CITATION.cff`](CITATION.cff) (GitHub mostra il pulsante "Cite this repository") e in [`codemeta.json`](codemeta.json).

## Codice di condotta

Lo sviluppo di questo software è coperto da un [codice di condotta](CODE_OF_CONDUCT.md).
