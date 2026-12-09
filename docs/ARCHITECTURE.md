# Architecture and data flow

Both diagrams describe the code in this repository, not an intended design.

## 1. System architecture

```mermaid
graph TD
    subgraph Data["Licensed data (not in this repo)"]
        A1[DAIC-WOZ session WAVs<br/>16 kHz] --> A2[Label CSVs<br/>train / dev partitions]
    end

    subgraph Offline["Offline pipeline (Python CLI)"]
        B1[dataset.py<br/>manifest + validation] --> B2[build.py<br/>feature cache]
        B2 --> B3[features.py<br/>209 features]
        B3 --> B4[splitting.py<br/>participant splits + leakage check]
        B4 --> B5[train.py<br/>nested grouped CV, selection]
        B5 --> B6[(artifacts/model_bundle.joblib)]
        B5 --> B7[artifacts/reports/metrics.json]
        B7 --> B8[scripts/analysis.py<br/>bootstrap CIs + OOF scatter]
    end

    subgraph Online["Serving (Streamlit / Render)"]
        C1[app/streamlit_app.py] --> C2[predict.py]
        C2 --> C3[audio.py<br/>decode, mono, 16 kHz, validate]
        C3 --> C4[features.py<br/>209 features]
        C4 --> C5[bundle pipeline<br/>impute → scale → ElasticNet]
        C5 --> C6[clip 0-24 → severity_band]
        C6 --> C7[tone.py<br/>descriptive table]
        C7 --> C8[result screen]
        B6 --> C2
    end
```

## 2. Audio-to-result data flow

```mermaid
sequenceDiagram
    participant U as User
    participant S as Streamlit app
    participant P as predict.py
    participant A as audio.py
    participant F as features.py
    participant M as model bundle
    participant T as tone.py

    U->>S: upload WAV/FLAC/OGG/MP3 (≤ 50 MB)
    S->>S: size check, temp file (deleted in finally)
    S->>P: predict_audio(temp_path, bundle)
    P->>A: preprocess_audio
    A->>A: decode → mono → 16 kHz
    A-->>P: waveform, sr, duration
    alt corrupt / silent / < 10 s
        A-->>S: AudioValidationError (clear message)
    end
    alt duration < 180 s
        P-->>S: AudioValidationError (too short to score)
    end
    P->>F: extract_features (209 values)
    F-->>P: OrderedDict of features
    P->>M: predict(row reindexed to bundle feature order)
    M-->>P: raw score
    P->>P: clip to 0-24, severity_band()
    P->>T: analyse(features, duration, reference)
    T-->>P: tone rows + plain English + "no emotion model"
    P-->>S: estimate, band, threshold flag, typical error, tone
    S-->>U: estimate · band · threshold comparison · error · tone table · disclaimer
```
