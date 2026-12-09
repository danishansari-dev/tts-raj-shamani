# Dataset Quality & Statistical Assessment Report

**Target Speaker:** Raj Shamani (Authorized Voice Dataset)  
**Generated Automatically From:** `dataset/metadata.csv`, `dataset/segments_index.csv`, `dataset/rejected/rejection_log.csv`

---

## 1. Core Summary Metrics

| Metric | Observed Value |
|---|---|
| **Total Clean Speech Duration** | **230.83 minutes** (3.847 hours) |
| **Accepted Audio Segments** | **884** |
| **Average Segment Duration** | 15.67 s |
| **Minimum Segment Duration** | 3.02 s |
| **Maximum Segment Duration** | 24.98 s |
| **Sample Rates** | `{'48000': 884}` |
| **Transcript Completeness** | 100.0% |
| **Mean Speaker Similarity (ECAPA-TDNN)** | 0.6869 (min: 0.5514) |
| **Mean Estimated SNR** | 35.48 dB |
| **Duplicate Segment Percentage** | 0.11% |
| **Rejected Segment Percentage** | 39.64% |
| **Transcripts Held for Manual Review** | 9 |

---

## 2. Language, Quality & Source Breakdown

### Language Distribution
| Language | Segments | Duration (min) |
|---|---:|---:|
| English | 707 | 182.18 |
| Hinglish | 143 | 41.14 |
| Hindi | 32 | 7.03 |
| ur | 2 | 0.49 |

### Quality Tiers
| Quality Tier | Segments |
|---|---:|
| high | 784 |
| medium | 100 |

### Recording Source Distribution
| Source ID | Accepted Segments | Clean Duration (min) |
|---|---:|---:|
| `RSS_FO297` | 118 | 23.73 |
| `RSS_FO153` | 107 | 29.75 |
| `RSS_EP032` | 95 | 24.03 |
| `RSS_EP003` | 42 | 10.09 |
| `RSS_Buzzsprout-77436` | 39 | 10.3 |
| `RSS_EP001` | 35 | 9.4 |
| `RSS_FO435` | 29 | 6.7 |
| `RSS_EP020` | 28 | 6.22 |
| `RSS_EP022` | 28 | 8.2 |
| `RSS_EP004` | 27 | 6.7 |
| `RSS_Buzzsprout-50622` | 26 | 7.32 |
| `RSS_EP025` | 26 | 7.55 |
| `RSS_Buzzsprout-53359` | 26 | 7.48 |
| `RSS_EP023` | 25 | 8.06 |
| `RSS_EP033` | 25 | 7.76 |
| `RSS_EP007` | 23 | 4.79 |
| `RSS_EP031` | 20 | 5.02 |
| `RSS_EP008` | 19 | 5.92 |
| `RSS_Buzzsprout-52295` | 18 | 4.94 |
| `RSS_Buzzsprout-51136` | 18 | 4.9 |
| `RSS_Buzzsprout-52270` | 17 | 4.21 |
| `RSS_EP006` | 15 | 4.77 |
| `RSS_EP005` | 15 | 4.41 |
| `RSS_EP028` | 14 | 4.22 |
| `RSS_EP029` | 12 | 3.14 |
| `RSS_EP024` | 11 | 3.21 |
| `RSS_Buzzsprout-74414` | 8 | 2.31 |
| `RSS_Buzzsprout-72534` | 6 | 2.31 |
| `RSS_Buzzsprout-74097` | 5 | 1.4 |
| `RSS_EP030` | 5 | 1.43 |
| `RSS_EP027` | 1 | 0.29 |
| `RSS_EP010` | 1 | 0.26 |

### Rejection Reason Breakdown
| Rejection Category | Count |
|---|---:|
| `wrong_speaker` | 487 |
| `duration_too_short` | 137 |
| `other_speaker_or_overlap` | 116 |
| `low_snr` | 4 |
| `duplicate_segment` | 2 |

## 3. Session-Grouped Data Splits (Leakage-Free)

| Split | Segments | Duration (min) |
|---|---:|---:|
| `train` | 671 | 183.08 |
| `validation` | 118 | 23.73 |
| `test` | 95 | 24.03 |

---

## 4. Visualizations

1. ![Audio Duration Distribution](figures/01_audio_duration_distribution.png)
2. ![Language Distribution](figures/02_language_distribution.png)
3. ![Segment Duration Histogram](figures/03_segment_duration_histogram.png)
4. ![Audio Quality Distribution](figures/04_audio_quality_distribution.png)
5. ![Recording Source Distribution](figures/05_recording_source_distribution.png)
