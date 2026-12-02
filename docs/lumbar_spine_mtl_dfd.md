# Lumbar Spine MRI MTL — Data Flow Diagram

> **Scope/status:** This diagram describes the intended end-to-end project
> workflow and the implemented MTL scaffold. The checkout currently lacks the
> `process/` exporter package, `models/components/patient_volume_dataset.py`,
> `data/DICOM/`, and `data/labels.csv`; the DICOM export/stack flow is therefore
> not runnable in this checkout as-is. The DICOM series previously inspected
> under `data/01_MRI_Data/...` are not the configured `data/DICOM/` source.
>
> **Clinical safety:** Research software only; not a diagnostic system.
> Radiology impressions, post-scan notes, and diagnostic ground truth must
> never be sent into either context encoder.

## End-to-end DFD

![Rendered end-to-end data flow diagram](lumbar_spine_mtl_dfd.svg)

```mermaid
flowchart LR
    %% External actors / local sources
    Radiologist["Radiologist / annotator"]
    Operator["Operator"]
    DICOM["DICOM source<br/>data/DICOM/&lt;patient&gt;/&lt;series&gt;/"]
    Clinical["Pre-imaging context<br/>referral note OR allowlisted<br/>age / symptoms / sex"]
    FeatureCSV["Upstream feature CSV<br/>(required if using build_labels)"]
    MissingCheckout["Current checkout gap<br/>process package + configured DICOM<br/>and labels.csv unavailable"]

    %% Preparation and persistent stores
    subgraph PREP["A. Local data preparation"]
        Preview["P1 · process.preview<br/>validate and summarize series"]
        Extract["P2 · process.extract<br/>dicom_png + group_by_series"]
        PNG[("PNG exports<br/>per series / patient")]
        Manifests[("Series + root manifest.csv<br/>paths, IDs, DICOM metadata,<br/>geometry, intensity statistics · PHI")]
        BuildLabels["Optional · process.build_labels<br/>requires upstream features;<br/>never infer labels from MRI"]
        PatientLabels[("data/labels.csv<br/>patient_id + context fields +<br/>separate post-scan targets")]
        StackSAG1["P3 · process.stack_patient_volumes<br/>T1_TSE_SAG"]
        StackSAG2["P3 · process.stack_patient_volumes<br/>T2_TSE_SAG"]
        StackAX["P3 · process.stack_patient_volumes<br/>T2_TSE_TRA"]
        StackOther["Optional stack<br/>T1_TSE_TRA"]
        VolumeSAG1[("volume.pt<br/>T1_TSE_SAG / patient")]
        VolumeSAG2[("volume.pt<br/>T2_TSE_SAG / patient")]
        VolumeAX[("volume.pt<br/>T2_TSE_TRA / patient")]
        VolumeOther[("volume.pt<br/>T1_TSE_TRA / patient")]
    end

    %% Data ingest and MTL
    subgraph MTL["B. Archived MTL workflow · unused/models/mtl_framework"]
        Dataset["StackedLumbarDataset<br/>center 2D slice per series<br/>resize to 224 × 224<br/>image [B,3,224,224]"]
        Split["Patient-disjoint split<br/>train / eval / test<br/>seeded, 70 / 15 / 15"]
        ImageEncoder["UNet2DBase<br/>bottleneck + decoded map<br/>[B,C,224,224]"]
        ContextChoice{"CONTEXT_MODE"}
        BERT["ClinicalBERTEncoder<br/>pre-imaging notes only"]
        Tabular["TabularCSVEncoder<br/>pre-imaging allowlist only"]
        Fusion["MultimodalUNetBackbone<br/>cross-attention fusion<br/>shared feature dictionary"]
        SegTask["SpineSegmentationTask<br/>vertebrae / discs / thecal sac"]
        LocTask["DiscLevelLocalizationTask<br/>L1-L2 … L5-S1 (y,x)"]
        PathTask["DiscPathologyClassificationTask<br/>detection + morphology + zones"]
        MTLModel["MultimodalMTLModel<br/>task routing + uncertainty-weighted loss"]
        Eval["Evaluation / held-out test<br/>loss; test evaluated once"]
        Checkpoint[("Model checkpoint<br/>weights + config + split metadata")]
        Report["Research prediction report<br/>per-level scores / coordinates<br/>not a diagnosis"]
    end

    %% Intended process flows
    Operator --> Preview
    MissingCheckout -. "required before execution" .-> Preview
    MissingCheckout -. "required before execution" .-> Extract
    MissingCheckout -. "required before execution" .-> StackSAG1
    DICOM --> Preview
    Preview -->|"accepted/rejected files;<br/>patient IDs; missing series"| Extract
    DICOM --> Extract
    Extract --> PNG
    Extract --> Manifests
    Radiologist -->|"independent clinical labeling"| FeatureCSV
    FeatureCSV --> BuildLabels
    BuildLabels --> PatientLabels
    Radiologist -->|"validated targets entered separately"| PatientLabels
    Manifests --> StackSAG1
    Manifests --> StackSAG2
    Manifests --> StackAX
    Manifests --> StackOther
    PNG --> StackSAG1
    PNG --> StackSAG2
    PNG --> StackAX
    PNG --> StackOther
    PatientLabels --> StackSAG1
    PatientLabels --> StackSAG2
    PatientLabels --> StackAX
    StackSAG1 --> VolumeSAG1
    StackSAG2 --> VolumeSAG2
    StackAX --> VolumeAX
    StackOther --> VolumeOther

    VolumeSAG1 --> Dataset
    VolumeSAG2 --> Dataset
    VolumeAX --> Dataset
    PatientLabels -->|"safe context columns → context;<br/>targets → target bundle"| Dataset
    Clinical -->|"pre-imaging values only"| PatientLabels
    Radiologist -->|"independent, validated targets"| PatientLabels
    Dataset -->|"patient samples"| Split
    Split -->|"image batches"| ImageEncoder
    Split -->|"pre-imaging context batch"| ContextChoice
    Split -->|"post-scan targets for supervised loss only"| MTLModel
    ContextChoice -->|"clinical_bert"| BERT
    ContextChoice -->|"csv_labels"| Tabular
    BERT --> Fusion
    Tabular --> Fusion
    ImageEncoder -->|"image features"| Fusion
    Fusion -->|"shared features"| MTLModel
    MTLModel -->|"shared features"| SegTask
    MTLModel -->|"shared features"| LocTask
    MTLModel -->|"shared features"| PathTask
    SegTask -->|"mask logits / loss"| MTLModel
    LocTask -->|"coordinates / loss"| MTLModel
    PathTask -->|"detection, morphology, zones / loss"| MTLModel
    Split -->|"evaluation / test batches"| Eval
    MTLModel -->|"predictions + aggregate loss"| Eval
    MTLModel --> Checkpoint
    Checkpoint -->|"restore trained weights"| MTLModel
    MTLModel --> Report

    %% Explicit security boundary / leakage prohibition
    PatientLabels -. "post-scan targets ONLY enter task losses;<br/>never context encoders" .-> MTLModel
    Manifests -. "PHI: access-controlled local storage;<br/>do not commit or publish" .-> Operator
    Radiologist -. "post-scan reports/impressions<br/>must NOT enter context" .-> ContextChoice

    classDef missing stroke-dasharray: 5 5,fill:#fff4e5,stroke:#b36b00;
    classDef sensitive fill:#ffe7e7,stroke:#a11;
    classDef model fill:#e7f0ff,stroke:#357;
    class Manifests,PatientLabels,Checkpoint sensitive;
    class MissingCheckout missing;
    class Dataset,ImageEncoder,ContextChoice,BERT,Tabular,Fusion,MTLModel,SegTask,LocTask,PathTask,Eval,Report model;
```

## Trust boundaries and interpretation

The class/package structure is shown in the companion
[UML class diagram](lumbar_spine_mtl_uml.svg).
Package-scoped diagrams for every MTL package/folder are indexed in
[docs/uml/](uml/README.md).

1. **DICOM to prepared artifacts:** DICOM series are read locally. Preview is
   expected before export; it identifies accepted/rejected files, patient IDs,
   and missing recognized series. Grouped extraction emits PNGs and manifests.
   Manifest paths and metadata may contain PHI.
2. **Labels and context are separate flows:** `patient_id` joins the patient
   records. Only information known before the index scan may populate clinical
   context. Post-scan targets are supplied to task losses only. `build_labels`
   requires a genuine upstream clinical feature CSV; it does not extract
   features from images.
3. **Volume limitations:** Per-series `volume.pt` files are stacked image
   arrays, not registered multimodal data. PNG normalization is independently
   applied per slice, and stacking does not preserve DICOM orientation or
   register series. The current 2D dataset picks the center slice from each
   series independently; matching anatomy across channels is not guaranteed.
4. **Patient-level evaluation:** Rows for one patient must remain within one
   split. The implemented runner uses seeded 70/15/15 patient-disjoint
   train/eval/test subsets. Training requires a real, non-empty manifest and
   referenced image files; missing inputs fail instead of generating samples.
5. **Current checkout:** The diagram's `process.*` preparation components are
   intended repository dependencies, not present files in the inspected
   checkout. The archived runner is available as
   `python -m unused.models.mtl_framework.run_pipeline --stage preview`
   only after obtaining the repository revision that contains the actual
   `process` package and the configured local inputs.

## Artifact locations

| Artifact | Relative path |
|---|---|
| DICOM source | `data/DICOM/` |
| PNG export + manifests | `data/prepared/case-06/` |
| Patient labels | `data/labels.csv` |
| Series volume stacks | `data/prepared/stack/<SERIES>/<PATIENT_ID>/volume.pt` |
| Archived MTL implementation | `unused/models/mtl_framework/` |
| Default model checkpoint | `checkpoints/lumbar_mtl.pt` |
