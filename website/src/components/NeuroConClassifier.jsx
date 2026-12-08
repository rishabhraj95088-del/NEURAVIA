import { useEffect, useState } from 'react';
import {
  AlertCircle,
  BrainCircuit,
  CheckCircle2,
  LoaderCircle,
  ShieldAlert,
} from 'lucide-react';

import {
  getNeuroConModelInfo,
  getPatientNeuroConPredictions,
  predictNeuroCon,
  uploadMRI,
  startMRIProcessing,
  getMRIScanResults,
} from '../api';

const wait = (milliseconds) =>
  new Promise((resolve) => setTimeout(resolve, milliseconds));

const formatFeatureName = (feature) =>
  feature
    .replace(/_normalized$/, '')
    .replace(/\b\w/g, (letter) => letter.toUpperCase());

export default function NeuroConClassifier({ patientId }) {
  const [modelInfo, setModelInfo] = useState(null);
  const [modelType, setModelType] = useState('combined');
  const [age, setAge] = useState('');
  const [sex, setSex] = useState('');
  const [features, setFeatures] = useState({});
  const [uploadFile, setUploadFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState('');
  const [loadingInfo, setLoadingInfo] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(null);
  const [predictionHistory, setPredictionHistory] = useState([]);
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyError, setHistoryError] = useState('');

  useEffect(() => {
    let active = true;

    async function loadInfo() {
      try {
        const info = await getNeuroConModelInfo();

        if (active) {
          setModelInfo(info);
        }
      } catch (err) {
        if (active) {
          setError(err.message || 'Unable to load model information.');
        }
      } finally {
        if (active) {
          setLoadingInfo(false);
        }
      }
    }

    loadInfo();

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!patientId) {
      setPredictionHistory([]);
      return undefined;
    }

    let active = true;
    setHistoryLoading(true);
    setHistoryError('');

    getPatientNeuroConPredictions(patientId)
      .then((response) => {
        if (active) {
          setPredictionHistory(response.predictions ?? []);
        }
      })
      .catch((err) => {
        if (active) {
          setHistoryError(err.message || 'Unable to load prediction history.');
        }
      })
      .finally(() => {
        if (active) setHistoryLoading(false);
      });

    return () => {
      active = false;
    };
  }, [patientId]);

  const refreshPredictionHistory = async () => {
    if (!patientId) return;

    try {
      const response = await getPatientNeuroConPredictions(patientId);
      setPredictionHistory(response.predictions ?? []);
      setHistoryError('');
    } catch (err) {
      setHistoryError(err.message || 'Unable to refresh prediction history.');
    }
  };

  const handleFeatureChange = (feature, value) => {
    setFeatures((previous) => ({
      ...previous,
      [feature]: value,
    }));

    setResult(null);
  };

  const handleAutomaticMRIAnalysis = async () => {
    setError('');

    if (import.meta.env.PROD) {
      setError(
        'Automatic MRI processing is currently unavailable on the deployed research platform.'
      );
      setUploadStatus('');
      return;
    }

    if (!patientId) {
      setError('Open a patient profile before uploading an MRI or running a patient-linked classification.');
      return;
    }
    setResult(null);
    setUploadStatus('');

    if (!uploadFile) {
      setError('Please select an MRI file first.');
      return;
    }

    const filename = uploadFile.name.toLowerCase();

    if (!filename.endsWith('.nii') && !filename.endsWith('.nii.gz')) {
      setError('Only .nii and .nii.gz files are supported.');
      return;
    }

    if (uploadFile.size > 100 * 1024 * 1024) {
      setError('MRI file exceeds the 100 MB upload limit.');
      return;
    }

    if (modelType === 'combined') {
      const numericAge = Number(age);

      if (!age || !Number.isFinite(numericAge) || numericAge <= 0 || numericAge > 120) {
        setError('Enter a valid patient age before classification.');
        return;
      }

      if (!['M', 'F'].includes(sex)) {
        setError('Select patient sex before classification.');
        return;
      }
    }

    setUploading(true);

    try {
      setUploadStatus('Uploading MRI scan...');

      const uploaded = await uploadMRI(uploadFile, patientId);

      if (!uploaded.scan_id) {
        throw new Error('Upload completed without a scan ID.');
      }

      setUploadStatus('MRI uploaded. Starting image processing...');

      await startMRIProcessing(uploaded.scan_id);

      setUploadStatus(
        'Processing MRI: N4 bias correction and SynthSeg segmentation...'
      );

      let scanResults = null;
      const maximumAttempts = 1440;

      for (let attempt = 0; attempt < maximumAttempts; attempt += 1) {
        await wait(5000);

        scanResults = await getMRIScanResults(uploaded.scan_id);
        if (scanResults.analysis_status === 'processing_failed') {
          throw new Error(
            scanResults.message || 'MRI processing failed.'
          );
        }

        if (scanResults.mri_features) {
          break;
        }

        const pendingStatuses = [
          'queued',
          'processing',
          'uploaded_not_analyzed',
        ];

        if (!pendingStatuses.includes(scanResults.analysis_status)) {
          throw new Error(
            `Unexpected MRI processing status: ${scanResults.analysis_status}`
          );
        }
      }

      if (!scanResults?.mri_features) {
        throw new Error(
          'MRI processing timed out. Check the backend processing logs.'
        );
      }

      const expectedFeatures = modelInfo?.mri_features ?? [];
      const extractedFeatures = scanResults.mri_features;

      if (
        expectedFeatures.length !== 32 ||
        Object.keys(extractedFeatures).length !== 32 ||
        expectedFeatures.some(
          (feature) =>
            !Number.isFinite(Number(extractedFeatures[feature]))
        )
      ) {
        throw new Error(
          'Extracted MRI features do not match the model feature schema.'
        );
      }

      const mriFeatures = {};

      expectedFeatures.forEach((feature) => {
        mriFeatures[feature] = Number(extractedFeatures[feature]);
      });

      setFeatures(mriFeatures);
      setUploadStatus('MRI processing completed. Running classification...');

      const payload = {
        patient_id: Number(patientId),
        model_type: modelType,
        mri_features: mriFeatures,
      };

      if (modelType === 'combined') {
        payload.age = Number(age);
        payload.sex = sex;
      }

      const prediction = await predictNeuroCon(payload);

      setResult(prediction);
      await refreshPredictionHistory();
      setUploadStatus(
        'Automatic MRI processing and classification completed.'
      );
    } catch (err) {
      setError(err.message || 'Automatic MRI analysis failed.');
      setUploadStatus('MRI workflow did not complete.');
    } finally {
      setUploading(false);
    }
  };

  const handleSubmit = async (event) => {
    event.preventDefault();
    setError('');

    if (!patientId) {
      setError('Open a patient profile before running a patient-linked classification.');
      return;
    }
    setResult(null);

    if (!modelInfo?.mri_features?.length) {
      setError('MRI feature schema is unavailable.');
      return;
    }

    if (modelType === 'combined') {
      const numericAge = Number(age);

      if (!age || !Number.isFinite(numericAge) || numericAge <= 0 || numericAge > 120) {
        setError('Enter a valid age between 1 and 120.');
        return;
      }

      if (!['M', 'F'].includes(sex)) {
        setError('Select the patient sex for the combined model.');
        return;
      }
    }

    const missingFeatures = modelInfo.mri_features.filter(
      (feature) =>
        features[feature] === undefined ||
        features[feature] === '' ||
        !Number.isFinite(Number(features[feature]))
    );

    if (missingFeatures.length > 0) {
      setError(
        `Please enter all 32 MRI values. ${missingFeatures.length} feature(s) are missing.`
      );
      return;
    }

    const mriFeatures = {};

    for (const feature of modelInfo.mri_features) {
      const value = Number(features[feature]);

      if (!Number.isFinite(value)) {
        setError(`Invalid value for ${formatFeatureName(feature)}.`);
        return;
      }

      mriFeatures[feature] = value;
    }

    const payload = {
      patient_id: Number(patientId),
      model_type: modelType,
      mri_features: mriFeatures,
    };

    if (modelType === 'combined') {
      payload.age = Number(age);
      payload.sex = sex;
    }

    setPredicting(true);

    try {
      const prediction = await predictNeuroCon(payload);
      setResult(prediction);
      await refreshPredictionHistory();
    } catch (err) {
      setError(err.message || 'Prediction failed. Please try again.');
    } finally {
      setPredicting(false);
    }
  };

  if (loadingInfo) {
    return (
      <div className="panel mri-loading">
        <LoaderCircle className="spin" size={22} />
        Loading NeuroCon model information...
      </div>
    );
  }

  return (
    <>
      <div className="section-heading">
        <div>
          <div className="eyebrow">EXPERIMENTAL MRI CLASSIFICATION</div>
          <h2>NeuroCon Classifier</h2>
          <p>Cross-sectional Parkinson's disease versus control classification.</p>
        </div>
      </div>

      <section className="mri-intro-panel panel">
        <div className="mri-intro-icon">
          <BrainCircuit size={27} />
        </div>

        <div>
          <h3>NeuroCon Research Model</h3>
          <p>
            Analyze 32 normalized MRI regional volume features using
            experimental machine-learning models trained on the NeuroCon
            research dataset.
          </p>

          <div className="small-pill">
            {modelInfo?.participants ?? 28} training participants
            {' · '}
            {modelInfo?.mri_feature_count ?? 32} MRI features
          </div>
        </div>
      </section>


      <div className="assessment-layout neurocon-layout">
        <section className="panel form-panel">
          <div className="form-intro">
            <div className="form-icon">
              <BrainCircuit size={21} />
            </div>
            <div>
              <h3>Classification Input</h3>
              <p>Enter the required research features.</p>
            </div>
          </div>

          <form onSubmit={handleSubmit}>
            <div className="field-group">
              <label htmlFor="neurocon-model">Classification model</label>
              <p className="field-help">
                Choose which input features the model will use.
              </p>

              <select
                id="neurocon-model"
                value={modelType}
                onChange={(event) => {
                  setModelType(event.target.value);
                  setResult(null);
                  setError('');
                }}
              >
                <option value="combined">Combined — MRI + demographics</option>
                <option value="mri_only">MRI only — 32 MRI features</option>
              </select>
            </div>

            {modelType === 'combined' && (
              <div className="neurocon-demographics">
                <div className="field-group">
                  <label htmlFor="neurocon-age">
                    Patient age <span className="required">*</span>
                  </label>
                  <input
                    id="neurocon-age"
                    type="number"
                    min="1"
                    max="120"
                    step="1"
                    value={age}
                    onChange={(event) => setAge(event.target.value)}
                    placeholder="Enter age"
                  />
                </div>

                <div className="field-group">
                  <label htmlFor="neurocon-sex">
                    Sex <span className="required">*</span>
                  </label>
                  <select
                    id="neurocon-sex"
                    value={sex}
                    onChange={(event) => setSex(event.target.value)}
                  >
                    <option value="">Select sex</option>
                    <option value="M">Male</option>
                    <option value="F">Female</option>
                  </select>
                </div>
              </div>
            )}

            <div className="neurocon-upload-section">
              <div className="neurocon-feature-heading">
                <h3>Automatic MRI Analysis</h3>
                <span>Recommended workflow</span>
              </div>

              <p className="field-help">
                Upload a T1-weighted NIfTI MRI scan. The backend will perform
                image correction, segmentation, feature extraction and
                experimental classification automatically.
              </p>

              <div className="field-group">
                <label htmlFor="neurocon-mri-file">
                  Select MRI scan
                </label>
                <input
                  id="neurocon-mri-file"
                  type="file"
                  accept=".nii,.nii.gz"
                  disabled={uploading}
                  onChange={(event) => {
                    setUploadFile(event.target.files?.[0] ?? null);
                    setUploadStatus('');
                    setError('');
                    setResult(null);
                  }}
                />
                <p className="field-help">
                  Accepted formats: .nii and .nii.gz. Maximum size: 100 MB.
                  Use a de-identified, appropriately prepared T1-weighted scan.
                </p>
              </div>

              <button
                type="button"
                className="primary-button submit-button"
                onClick={handleAutomaticMRIAnalysis}
                disabled={uploading || predicting || !uploadFile}
              >
                {uploading ? (
                  <>
                    <LoaderCircle className="spin" size={17} />
                    Processing MRI...
                  </>
                ) : (
                  <>
                    <BrainCircuit size={17} />
                    Upload and Analyze MRI
                  </>
                )}
              </button>

              {uploadStatus && (
                <div className="direction-note" role="status">
                  {uploading && (
                    <LoaderCircle className="spin" size={15} />
                  )}
                  {' '}
                  {uploadStatus}
                </div>
              )}
            </div>

            <div className="neurocon-manual-divider">
              <span>OR ENTER FEATURES MANUALLY</span>
            </div>

            <div className="neurocon-feature-heading">
              <h3>MRI Regional Features</h3>
              <span>{modelInfo?.mri_feature_count ?? 32} required</span>
            </div>

            <p className="field-help">
              Enter the normalized regional volume values using the same
              preprocessing and normalization protocol as the training data.
            </p>

            <div className="neurocon-feature-grid">
              {modelInfo?.mri_features?.map((feature) => (
                <div className="field-group" key={feature}>
                  <label htmlFor={`feature-${feature}`}>
                    {formatFeatureName(feature)}
                    {' '}
                    <span className="required">*</span>
                  </label>

                  <input
                    id={`feature-${feature}`}
                    type="number"
                    step="any"
                    value={features[feature] ?? ''}
                    onChange={(event) =>
                      handleFeatureChange(feature, event.target.value)
                    }
                    placeholder="Enter normalized value"
                    required
                  />
                </div>
              ))}
            </div>

            {error && (
              <div className="form-error" role="alert">
                <AlertCircle size={16} />
                <span>{error}</span>
              </div>
            )}

            <button
              type="submit"
              className="primary-button submit-button"
              disabled={predicting || !modelInfo?.mri_features?.length}
            >
              {predicting ? (
                <>
                  <LoaderCircle className="spin" size={17} />
                  Analyzing MRI features...
                </>
              ) : (
                <>
                  <BrainCircuit size={17} />
                  Run NeuroCon Classification
                </>
              )}
            </button>
          </form>

          <div className="form-disclaimer">
            <ShieldAlert size={14} />
            Only use appropriately processed and de-identified research data.
          </div>
        </section>

        <section className="panel result-panel">
          {!result ? (
            <div className="empty-result">
              <div className="empty-result-icon">
                <BrainCircuit size={32} />
              </div>
              <h3>Classification Results</h3>
              <p>
                Complete all required inputs and run the classifier to view
                its experimental output.
              </p>
            </div>
          ) : (
            <>
              <div className="result-success">
                <CheckCircle2 size={16} />
                Classification completed
              </div>

              <div className="result-overline">PREDICTED CLASS</div>
              <div className="neurocon-predicted-label">
                {result.prediction.label}
              </div>

              <div className="result-horizon">
                Model: {result.model_type === 'combined' ? 'MRI + demographics' : 'MRI only'}
              </div>

              <div className="result-divider" />

              <div className="neurocon-probability">
                <div>
                  <span>PD class probability</span>
                  <strong>
                    {(result.prediction.pd_probability * 100).toFixed(1)}%
                  </strong>
                </div>

                <div className="neurocon-probability-track">
                  <div
                    className="neurocon-probability-fill"
                    style={{
                      width: `${result.prediction.pd_probability * 100}%`,
                    }}
                  />
                </div>
              </div>

              <div className="neurocon-probability">
                <div>
                  <span>Control class probability</span>
                  <strong>
                    {(result.prediction.control_probability * 100).toFixed(1)}%
                  </strong>
                </div>

                <div className="neurocon-probability-track">
                  <div
                    className="neurocon-control-fill"
                    style={{
                      width: `${result.prediction.control_probability * 100}%`,
                    }}
                  />
                </div>
              </div>

              <div className="direction-note">
                These are model output probabilities, not calibrated clinical
                risks or diagnostic certainty.
              </div>


            </>
          )}
        </section>

        {patientId && (
          <section className="panel neurocon-history">
            <div className="section-heading">
              <div>
                <div className="eyebrow">PATIENT RECORD</div>
                <h2>Prediction History</h2>
                <p>Saved NeuroCon classifications for this patient.</p>
              </div>
              <span className="history-count">
                {predictionHistory.length} record(s)
              </span>
            </div>

            {historyLoading ? (
              <div className="mri-loading">
                <LoaderCircle className="spin" size={18} />
                Loading prediction history...
              </div>
            ) : historyError ? (
              <div className="form-error">
                <AlertCircle size={16} />
                {historyError}
              </div>
            ) : predictionHistory.length === 0 ? (
              <div className="empty-result">
                <BrainCircuit size={26} />
                <h3>No previous predictions</h3>
                <p>Completed patient-linked classifications will appear here.</p>
              </div>
            ) : (
              <div className="neurocon-history-list">
                {predictionHistory.map((item) => (
                  <article className="neurocon-history-item" key={item.id}>
                    <div className="neurocon-history-main">
                      <strong>{item.predicted_label}</strong>
                      <span>
                        {item.model_type === 'combined'
                          ? 'MRI + demographics'
                          : 'MRI only'}
                      </span>
                    </div>

                    <div className="neurocon-history-probabilities">
                      <span>
                        PD: {(Number(item.pd_probability) * 100).toFixed(1)}%
                      </span>
                      <span>
                        Control: {(Number(item.control_probability) * 100).toFixed(1)}%
                      </span>
                    </div>

                    <time>
                      {item.created_at
                        ? new Date(item.created_at).toLocaleString()
                        : 'Date unavailable'}
                    </time>
                  </article>
                ))}
              </div>
            )}
          </section>
        )}
      </div>
    </>
  );
}
