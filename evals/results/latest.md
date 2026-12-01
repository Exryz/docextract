# docextract Evaluation Benchmark Report

**Mode:** Offline Deterministic Benchmark (ScriptedLLM + PDF Layout + Validation Engine)  
**Total Samples Evaluated:** 24 (9 clean/scan, 15 fault-injected)

> Note: Offline mode runs `ScriptedLLM` (echoing synthetic ground-truth JSON) to deterministically verify PDF layout extraction, normalized bbox grounding, and financial/IBAN validation rules. Extraction F1 reflects schema roundtrip invariants rather than live LLM accuracy.

## Overall Pipeline Metrics

| Metric | Score |
|---|---|
| Bounding-Box Grounding Coverage | 99.1% |
| Fault-Injection Catch Rate | 100.0% |
| Clean Auto-Approval Rate | 100.0% |
| Mean Pipeline Latency | 14.8 ms |
| Schema Roundtrip Micro F1 (ScriptedLLM) | 100.0% |
| Total Exact-Match (ScriptedLLM) | 100.0% |

## Breakdown by Document Layout

| Layout | Samples | Clean Auto-Approve | Bbox Grounding | Fault Catch Rate |
|---|---|---|---|---|
| `corporate_table` | 8 | 100.0% | 99.1% | 100.0% |
| `modern_sidebar` | 8 | 100.0% | 99.2% | 100.0% |
| `thermal_receipt` | 8 | 100.0% | 98.9% | 100.0% |
