import { useState } from 'react'
import axios from 'axios'
import './App.css'

const API_URL = 'http://127.0.0.1:8000'

function App() {
  const [title, setTitle] = useState('')
  const [text, setText] = useState('')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [result, setResult] = useState(null)
  const examples = {
  fake: {
    title: "SHOCKING: Doctors HATE This One Trick That Big Pharma Is Hiding From You!!!",
    text: "You wont BELIEVE what scientists dont want you to know about this SHOCKING discovery! Big pharma is furious because this simple trick destroys their profits completely. Thousands of people are waking up to the truth that has been hidden for decades. Share this before it gets banned and censored!"
  },
  real: {
    title: "New Study Finds Link Between Sleep and Memory Retention",
    text: "Researchers at Stanford University published a study in the Journal of Neuroscience this week, according to a statement from the university. The peer-reviewed research, led by Dr. Anna Kim, found that participants who slept eight hours performed better on memory tests than those who slept five hours. The study surveyed 200 adults over six months. Dr. Kim told reporters that further research is needed to confirm the findings across larger populations."
  }
}

const loadExample = (type) => {
  setTitle(examples[type].title)
  setText(examples[type].text)
  setResult(null)
  setError(null)
}

  const handleAnalyze = async () => {
    setError(null)
    setResult(null)

    if (text.trim().length < 30) {
      setError('Please paste at least a few sentences of article text.')
      return
    }

    setLoading(true)
    try {
      const response = await axios.post(`${API_URL}/analyze`, { title, text })
      setResult(response.data)
    } catch (err) {
      setError(
        err.response?.data?.detail ||
        'Could not reach the analysis server. Make sure the backend is running.'
      )
    } finally {
      setLoading(false)
    }
  }

  const scoreClass = (p) => {
    if (p >= 0.6) return 'high'
    if (p >= 0.4) return 'mid'
    return 'low'
  }

  return (
    <div className="app">
      <div className="header">
        <h1>Pattern Miner</h1>
        <p>Mines linguistic patterns from news text — it flags style, not truth.</p>
      </div>
      <div className="example-buttons">
        <button className="example-btn" onClick={() => loadExample('fake')}>Try a suspicious example</button>
        <button className="example-btn" onClick={() => loadExample('real')}>Try a credible example</button>
      </div>

      <div className="input-card">
        <label>Headline (optional)</label>
        <input
          type="text"
          placeholder="Paste the article headline here..."
          value={title}
          onChange={(e) => setTitle(e.target.value)}
        />

        <label>Article Text</label>
        <textarea
          placeholder="Paste the full article text here (at least a few sentences)..."
          value={text}
          onChange={(e) => setText(e.target.value)}
        />

        <button className="analyze-btn" onClick={handleAnalyze} disabled={loading}>
          {loading ? 'Mining patterns...' : 'Analyze Article'}
        </button>
      </div>

      {error && <div className="error-box">{error}</div>}

      {result && (
        <div className="results">
          <div className="score-card">
            <div className={`score-number ${scoreClass(result.fake_probability)}`}>
              {Math.round(result.fake_probability * 100)}%
            </div>
            <div className="score-sublabel">Probability of misleading-style patterns</div>
            <div className="confidence-label">{result.confidence_label}</div>
          </div>

          <div className="section">
            <h3>Content Type Cluster</h3>
            <div className="cluster-badge">{result.cluster.name}</div>
            <div className="cluster-stat">
              Historically, {Math.round(result.cluster.fake_share_in_training_data * 100)}%
              of training articles in this cluster were labeled misleading.
            </div>
          </div>

          <div className="section">
            <h3>Mined Patterns</h3>
            <div className="pattern-list">
              {result.patterns.map((p, i) => (
                <span className="pattern-chip" key={i}>{p.explanation}</span>
              ))}
            </div>
          </div>

          <div className="section">
            <h3>AI Explanation</h3>
            <p className="ai-explanation">{result.ai_explanation}</p>
          </div>

          {result.closest_real_article && (
            <div className="section">
              <h3>Closest Related Credible Article</h3>
              <p className="closest-article">
                {result.closest_real_article.title}{' '}
                <span className="sim">
                  ({Math.round(result.closest_real_article.similarity * 100)}% topical similarity)
                </span>
              </p>
            </div>
          )}

          <div className="section">
            <h3>Important Note</h3>
            <p className="disclaimer">{result.disclaimer}</p>
          </div>
        </div>
      )}
    </div>
  )
}

export default App