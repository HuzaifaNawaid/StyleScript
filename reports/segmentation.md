# Word Cutter evaluation • V9.1

**Module Four · Module 4 · SRS v2.0 §9.4, FR-02, T05, EV-08 and T09**

## Development result

All 13 distinct development photos returned ten selected crops. AI visual review accepted 130 of 130 selected slots and 13 of 13 complete sets. There were zero pending slots and zero manual replacements. V9 had the same recorded development score. These are reused tuning images. The result measures usability of selected crops, not transcription accuracy, detection of every word, or generalization to new writers.

The original SHA-256 hashes matched the V9 manifest. The CPU rerun matched 122 earlier visual decisions by file hash, coordinates and rendered crop. Eight slots were checked again (P001 #10, P003 #3/5/6, P004 #9/10, P010 #10 and P011 #10). The first pass included a wavy underline on Rainfall. Ranking now deprioritizes nearly continuous bottom strokes. The final P001 selection uses Factors in that slot. This heuristic may penalize connected cursive words. It reorders candidates without deleting strokes.

A complete single word may include punctuation or faint ruling. A merged pair, missing letter or distracting neighboring stroke fails. Repeated text at separate source locations is allowed. Count only the original automatic result. Manual recovery is separate. Detailed marks and hashes are in Outputs/Development/segmentation.csv. See each photo's page, mask, preview, selected boxes and tensor before reuse. Thin strokes on P010 and variable weight on P009 still merit attention.

## Controlled checks

The first three cases use DEV08. The remaining fixtures are generated locally. None enters EV-08. See Outputs/Stress/stress.csv and the two review grids.

| Condition | Inputs | Automatic outcome | Review |
|---|---:|---|---|
| Intensity scaled to 44% | 1 | Ten crops | Ten complete words, small remnant of ruling |
| Smooth local shadow up to 65% | 1 | Ten crops | Ten complete words, minor ruling |
| Gaussian blur, sigma 18 px | 1 | Rejected | Retry in focus |
| Blank page | 1 | Rejected | Request visible ink |
| Three words | 1 | Rejected | Found 3, need 10 |
| Invalid PNG bytes | 1 | Rejected | Request readable PNG/JPEG |

Four intentional rejections, one each for focus, missing ink, insufficient words and corrupt input. Zero unexpected rejections in the two lighting cases. These controlled examples cannot establish robustness on real low-light phone photos. The focus threshold is heuristic and sensitive to resolution.

## Volunteer acceptance gate

Official result pending. Recruit five consenting writers per member. Confirm twenty different people, IDs V01–V20, permission, no signatures or personal information. Do not train on their images. Keep the consent record separate and enable withdrawal. Use the shared roster to avoid ID collisions. Include natural poor lighting, shadows, plain and ruled paper, and ordinary and cursive handwriting. Record the first attempt and failure reason before retrying. Compare all 20 automatic sets with the original pages. At least 16 must pass EV-08. T09 also requires a logged full pipeline attempt for every ID, including failures. No volunteer result is inferred from a filename or a development score.
