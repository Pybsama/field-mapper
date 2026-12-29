# FieldMapper

AI-powered field profiling and relationship discovery for city transportation datasets. Upload a CSV or JSON file and get a data dictionary, field assessment, and relationship analysis — before ingestion, without a database.

## Quickstart

**Requirements:** Python 3.11+, [uv](https://docs.astral.sh/uv/getting-started/installation/), and a Hugging Face token.

```bash
git clone https://github.com/mlowrance25/field-mapper.git
cd field-mapper
uv sync
cp .env.example .env    # then set HF_TOKEN in .env
uv run streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501), click **Load sample dataset**, then pick a page in the sidebar.

## Token

Data Dictionary and Data Assessment call a model. The other pages don't, and need no token.

Use one of:

- **A token the project owner gives you.** Keep it private and only in `.env`.
- **Your own.** Create a [fine-grained token](https://huggingface.co/settings/tokens) with permission to make calls to Inference Providers. Free accounts include [no inference credits](https://huggingface.co/docs/inference-providers/pricing), so you need PRO or purchased credits.

The default model is `deepseek-ai/DeepSeek-V4.1-Flash`. In December 2026, running both AI pages on the sample cost about 1 cent. See `.env.example` to change the model, reasoning effort or billing organization, or to use Anthropic instead.

Field names, sample values and any dataset context you type are sent to the model provider. Don't load data you aren't allowed to share with it.

## Tracing (optional)

Set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and `LANGFUSE_HOST` in `.env` to record model calls in [LangFuse](https://langfuse.com). Each Dictionary or Assessment run is one trace tagged `project:field-mapper`, with tokens, time, errors, and counts of dropped, invented and flagged fields.

Your calls are recorded under your Hugging Face token's name, or `USER_NAME` if you set it. Only counts and metadata are sent unless you set `LANGFUSE_CAPTURE_CONTENT=true`. Without the keys, nothing is recorded.

## Sample data

[`lowlow25/eams_parquet`](https://huggingface.co/datasets/lowlow25/eams_parquet): 6,781 San Francisco sign inventory records from [SFMTA's public map service](https://services.sfmta.com/arcgis/rest/services/EAMS/signshop_mapviewer/MapServer). The service states no license, so check SFMTA's terms before reusing the data beyond testing. You can also upload your own CSV, JSON or Parquet file.

## Pages

| Page | What it does |
|------|-------------|
| Upload | Load the sample or your own dataset |
| Data Dictionary | AI-generated field descriptions, provenance, and confidence |
| Data Assessment | Field categories, classifiers, and related fields |
| Relationship Analysis | Cardinality, completeness and coverage checks between fields |
| Report | Findings you've added, ready to export |

## Tests

```bash
uv run --extra dev python -m pytest
```

No token or network needed.

## MCP Server

`mcp_server.py` exposes this repo's deterministic analyzers over stdio via MCP, as a second entry point alongside the Streamlit UI. See the module docstring for the planned HTTP/SSE + auth mode (PLAN-009 Phase 6).

### Test locally with MCP Inspector

Fastest way to interactively call tools and inspect raw request/response traffic — no client wiring needed:

```bash
npx @modelcontextprotocol/inspector .venv/bin/python mcp_server.py
```

- First run downloads the Inspector package via `npx` (cached after that — nothing installed globally).
- Opens a local web UI (prints a `localhost:6274` URL with an auth token — open that link).
- In the UI: **Tools** tab → **List Tools** → select a tool (e.g. `health_check`) → **Run Tool** → check the **Results** panel.
- The **Console** tab (right side) shows server log/notification output, not tool results.
- `Ctrl+C` in the terminal stops the server and Inspector.

### Wire into a real MCP client

To exercise it through Claude Code instead of Inspector:

```bash
claude mcp add fieldmapper "$(pwd)/.venv/bin/python" "$(pwd)/mcp_server.py"
```

Run that from the repo root. `claude mcp list` should then show `fieldmapper` connected. The server reads files under `data/` (or `FIELDMAPPER_DATA_ROOT`), for example `sample_data.csv`.

## License

The code is [MIT licensed](LICENSE). The sample dataset is not covered by it.
