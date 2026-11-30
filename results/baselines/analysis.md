# Analysis: baselines

## Accuracy per dataset

| System | mmlongbench | own | vidore_v3 |
|---|---|---|---|
| B1_text_rag | 37.4 (91) | 84.8 (33) | 68.3 (60) |
| B2_direct_vlm | 25.3 (91) | 24.2 (33) | – |
| B3_colqwen_rag | 42.9 (91) | 81.8 (33) | 71.7 (60) |
| DA_agent | 50.5 (91) | 90.9 (33) | 60.0 (60) |
| DA_agent_v2 | 51.6 (91) | 87.9 (33) | 61.7 (60) |
| DA_agent_v3 | 44.0 (91) | 84.8 (33) | 68.3 (60) |
| DA_v3_no_neighbours | 47.3 (91) | 87.9 (33) | 70.0 (60) |
| DA_v3_no_rerank | 45.1 (91) | 81.8 (33) | 60.0 (60) |

## Is it retrieval or reading?

Answerable questions only. *Hit* = at least one gold page in the top-k pages handed over.

| System | Hit rate | Accuracy when hit | Accuracy when missed |
|---|---|---|---|
| B1_text_rag | 73% | 55.2 (116) | 37.2 (43) |
| B3_colqwen_rag | 84% | 61.2 (134) | 44.0 (25) |
| DA_agent | 84% | 60.9 (133) | 34.6 (26) |
| DA_agent_v2 | 84% | 59.7 (134) | 40.0 (25) |
| DA_agent_v3 | 85% | 58.5 (135) | 33.3 (24) |
| DA_v3_no_neighbours | 85% | 61.5 (135) | 37.5 (24) |
| DA_v3_no_rerank | 84% | 55.2 (134) | 36.0 (25) |

## Who gets what right

- B1_text_rag vs B2_direct_vlm on 124 questions: both right 29, only B1_text_rag 33, only B2_direct_vlm 2, either 64 (51.6%)
- B1_text_rag vs B3_colqwen_rag on 184 questions: both right 76, only B1_text_rag 27, only B3_colqwen_rag 33, either 136 (73.9%)
- B1_text_rag vs DA_agent on 184 questions: both right 87, only B1_text_rag 16, only DA_agent 25, either 128 (69.6%)
- B1_text_rag vs DA_agent_v2 on 184 questions: both right 85, only B1_text_rag 18, only DA_agent_v2 28, either 131 (71.2%)
- B1_text_rag vs DA_agent_v3 on 184 questions: both right 82, only B1_text_rag 21, only DA_agent_v3 27, either 130 (70.7%)
- B1_text_rag vs DA_v3_no_neighbours on 184 questions: both right 83, only B1_text_rag 20, only DA_v3_no_neighbours 31, either 134 (72.8%)
- B1_text_rag vs DA_v3_no_rerank on 184 questions: both right 78, only B1_text_rag 25, only DA_v3_no_rerank 26, either 129 (70.1%)
- B2_direct_vlm vs B3_colqwen_rag on 124 questions: both right 22, only B2_direct_vlm 9, only B3_colqwen_rag 44, either 75 (60.5%)
- B2_direct_vlm vs DA_agent on 124 questions: both right 26, only B2_direct_vlm 5, only DA_agent 50, either 81 (65.3%)
- B2_direct_vlm vs DA_agent_v2 on 124 questions: both right 26, only B2_direct_vlm 5, only DA_agent_v2 50, either 81 (65.3%)
- B2_direct_vlm vs DA_agent_v3 on 124 questions: both right 28, only B2_direct_vlm 3, only DA_agent_v3 40, either 71 (57.3%)
- B2_direct_vlm vs DA_v3_no_neighbours on 124 questions: both right 28, only B2_direct_vlm 3, only DA_v3_no_neighbours 44, either 75 (60.5%)
- B2_direct_vlm vs DA_v3_no_rerank on 124 questions: both right 26, only B2_direct_vlm 5, only DA_v3_no_rerank 42, either 73 (58.9%)
- B3_colqwen_rag vs DA_agent on 184 questions: both right 88, only B3_colqwen_rag 21, only DA_agent 24, either 133 (72.3%)
- B3_colqwen_rag vs DA_agent_v2 on 184 questions: both right 86, only B3_colqwen_rag 23, only DA_agent_v2 27, either 136 (73.9%)
- B3_colqwen_rag vs DA_agent_v3 on 184 questions: both right 85, only B3_colqwen_rag 24, only DA_agent_v3 24, either 133 (72.3%)
- B3_colqwen_rag vs DA_v3_no_neighbours on 184 questions: both right 87, only B3_colqwen_rag 22, only DA_v3_no_neighbours 27, either 136 (73.9%)
- B3_colqwen_rag vs DA_v3_no_rerank on 184 questions: both right 81, only B3_colqwen_rag 28, only DA_v3_no_rerank 23, either 132 (71.7%)
- DA_agent vs DA_agent_v2 on 184 questions: both right 105, only DA_agent 7, only DA_agent_v2 8, either 120 (65.2%)
- DA_agent vs DA_agent_v3 on 184 questions: both right 97, only DA_agent 15, only DA_agent_v3 12, either 124 (67.4%)
- DA_agent vs DA_v3_no_neighbours on 184 questions: both right 98, only DA_agent 14, only DA_v3_no_neighbours 16, either 128 (69.6%)
- DA_agent vs DA_v3_no_rerank on 184 questions: both right 96, only DA_agent 16, only DA_v3_no_rerank 8, either 120 (65.2%)
- DA_agent_v2 vs DA_agent_v3 on 184 questions: both right 92, only DA_agent_v2 21, only DA_agent_v3 17, either 130 (70.7%)
- DA_agent_v2 vs DA_v3_no_neighbours on 184 questions: both right 94, only DA_agent_v2 19, only DA_v3_no_neighbours 20, either 133 (72.3%)
- DA_agent_v2 vs DA_v3_no_rerank on 184 questions: both right 92, only DA_agent_v2 21, only DA_v3_no_rerank 12, either 125 (67.9%)
- DA_agent_v3 vs DA_v3_no_neighbours on 184 questions: both right 109, only DA_agent_v3 0, only DA_v3_no_neighbours 5, either 114 (62.0%)
- DA_agent_v3 vs DA_v3_no_rerank on 184 questions: both right 98, only DA_agent_v3 11, only DA_v3_no_rerank 6, either 115 (62.5%)
- DA_v3_no_neighbours vs DA_v3_no_rerank on 184 questions: both right 98, only DA_v3_no_neighbours 16, only DA_v3_no_rerank 6, either 120 (65.2%)

## Saying "Not answerable"

| System | On unanswerable questions | False refusals on answerable |
|---|---|---|
| B1_text_rag | refused 22/23 | refused 25/161 |
| B2_direct_vlm | refused 17/23 | refused 43/101 |
| B3_colqwen_rag | refused 15/23 | refused 12/161 |
| DA_agent | refused 21/23 | refused 30/161 |
| DA_agent_v2 | refused 21/23 | refused 22/161 |
| DA_agent_v3 | refused 21/23 | refused 27/161 |
| DA_v3_no_neighbours | refused 21/23 | refused 27/161 |
| DA_v3_no_rerank | refused 21/23 | refused 32/161 |

## Grading

- B1_text_rag: 67 of 184 graded by the LLM judge, the rest by rules
- B2_direct_vlm: 6 of 124 graded by the LLM judge, the rest by rules
- B3_colqwen_rag: 68 of 184 graded by the LLM judge, the rest by rules
- DA_agent: 60 of 184 graded by the LLM judge, the rest by rules
- DA_agent_v2: 63 of 184 graded by the LLM judge, the rest by rules
- DA_agent_v3: 64 of 184 graded by the LLM judge, the rest by rules
- DA_v3_no_neighbours: 64 of 184 graded by the LLM judge, the rest by rules
- DA_v3_no_rerank: 61 of 184 graded by the LLM judge, the rest by rules
