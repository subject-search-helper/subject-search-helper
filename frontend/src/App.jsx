import { useState, useEffect } from 'react'
import './App.css'

const STAGE_LABELS = {
  queued: 'W kolejce...',
  crawl: 'Przeszukiwanie strony uczelni (crawl)...',
  extract: 'Wyciąganie danych przedmiotów...',
  catalogue: 'Budowanie katalogu...',
  match: 'Dopasowywanie przedmiotów...',
  done: 'Gotowe',
}

const SCOPES = [
  { value: 'all', label: 'Cała uczelnia' },
  { value: 'same_host', label: 'Tylko ta sama domena' }
]

const ADVANCED_FIELDS = [
  {
    key: 'beam',
    label: 'Szerokość wiązki przeszukiwania wstępnego',
    info: 'Większa wartość pozwala lepiej rozpoznać strukturę serwisu uczelni, ale wydłuża działanie.',
    min: 1, max: 30, step: 1, integer: true,
  },
  {
    key: 'threshold',
    label: 'Próg podobieństwa kosinusowego ścieżki',
    info: 'Niższa wartość zalecana tylko dla długich regularnych spisów przedmiotów.',
    min: 0.3, max: 0.9, step: 0.05,
  },
  {
    key: 'margin',
    label: 'Minimalna pewność klastra',
    info: 'Niższa wartość zalecana tylko dla długich regularnych spisów przedmiotów.',
    min: 0.1, max: 0.8, step: 0.05,
  },
]

function InfoTip({ text }) {
  return (
    <span className="info_tip" tabIndex={0} role="img" aria-label={text}>
      i
      <span className="info_tip_text" role="tooltip">{text}</span>
    </span>
  )
}

const ADVANCED_DEFAULTS = { beam: '20', threshold: '0.8', margin: '0.2' }

const EXTRA_FIELDS = [
  {
    key: 'max_depth',
    label: 'Maksymalna głębokość przeszukiwania',
    info: 'Maksymalna liczba kliknięć od strony startowej, na jaką crawler schodzi w głąb serwisu. Większa wartość pozwala dotrzeć do głębiej ukrytych przedmiotów, ale wydłuża działanie.',
    min: 1, max: 10, step: 1, integer: true,
  },
  {
    key: 'rerun_pages',
    label: 'Maksymalna liczba odwiedzonych odnośników',
    info: 'Limit odwiedzonych odnośników w ponownym przeszukaniu (rerun). Większa wartość daje pełniejszy katalog, ale znacznie wydłuża działanie.',
    min: 50, max: 6000, step: 50, integer: true,
  },
]

const EXTRA_DEFAULTS = { max_depth: '5', rerun_pages: '2000' }

function advancedError(field, raw) {
  if (raw.trim() === '') return 'Podaj wartość'
  const value = Number(raw)
  if (!Number.isFinite(value)) return 'To nie jest liczba'
  if (field.integer && !Number.isInteger(value)) return 'Wartość musi być całkowita'
  if (value < field.min || value > field.max) return `Dozwolony zakres: ${field.min} – ${field.max}`
  return ''
}

function hasErrors(fields, values) {
  return fields.some(field => advancedError(field, values[field.key]))
}

function NumberField({ field, value, onChange }) {
  const error = advancedError(field, value)
  return (
    <div className="advanced_field">
      <div className="advanced_label_row">
        <label htmlFor={`field_${field.key}`}>{field.label}</label>
        <InfoTip text={field.info} />
      </div>
      <input
        id={`field_${field.key}`}
        type="number"
        min={field.min}
        max={field.max}
        step={field.step}
        value={value}
        onChange={e => onChange(field.key, e.target.value)}
        className={error ? 'invalid' : ''}
      />
      <p className="field_hint">Zakres: {field.min} – {field.max}</p>
      {error && <p className="field_error">{error}</p>}
    </div>
  )
}

function newCourse() {
  return { id: Date.now() + Math.random(), title: '', description: '' }
}

const MODES = [
  { value: 'pipeline', label: 'Pełne wyszukiwanie (nie ma zapisanego katalogu)' },
  { value: 'match', label: 'Tylko dopasowanie' },
]


function UniversityPanel({ mode, setMode, link, setLink, scope, setScope, switchLanguage, setSwitchLanguage, advanced, setAdvanced, extra, setExtra, catalog, setCatalog, catalogs }) {
  return (
    <div className="control_panel">
      <h2>Tryb</h2>
      {MODES.map(option => (
        <label key={option.value} className="radio_option">
          <input
            type="radio"
            name="mode"
            value={option.value}
            checked={mode === option.value}
            onChange={e => setMode(e.target.value)}
          />
          {option.label}
        </label>
      ))}
      {mode === 'match' ? (
        <>
          <h2>Zapisany katalog</h2>
          <select value={catalog} onChange={e => setCatalog(e.target.value)}>
            <option value="">-- wybierz katalog --</option>
            {catalogs.map(c => (
              <option key={c.host} value={c.host}>{c.name}</option>
            ))}
          </select>
        </>
      ) : (
        <>
          <h2>Uczelnia zagraniczna</h2>
          <input
            type="url"
            placeholder="https://..."
            value={link}
            onChange={e => setLink(e.target.value)}
          />
          <h2>Zakres wyszukiwania</h2>
          {SCOPES.map(option => (
            <label key={option.value} className="radio_option">
              <input
                type="radio"
                name="scope"
                value={option.value}
                checked={scope === option.value}
                onChange={e => setScope(e.target.value)}
              />
              {option.label}
            </label>
          ))}
          <details className="advanced_settings">
            <summary>Ustawienia zaawansowane</summary>
            <label className="radio_option">
              <input
                type="checkbox"
                checked={switchLanguage}
                onChange={e => setSwitchLanguage(e.target.checked)}
              />
              Pozwól na wyszukiwanie w różnych wersjach językowych strony
            </label>
            {ADVANCED_FIELDS.map(field => (
              <NumberField
                key={field.key}
                field={field}
                value={advanced[field.key]}
                onChange={(key, value) => setAdvanced(prev => ({ ...prev, [key]: value }))}
              />
            ))}
          </details>
          <details className="advanced_settings">
            <summary>Ustawienia dodatkowe</summary>
            {EXTRA_FIELDS.map(field => (
              <NumberField
                key={field.key}
                field={field}
                value={extra[field.key]}
                onChange={(key, value) => setExtra(prev => ({ ...prev, [key]: value }))}
              />
            ))}
          </details>
        </>
      )}
    </div>
  )
}

function CoursesPanel({ courses, setCourses, term, setTerm }) {
  function updateCourse(id, field, value) {
    setCourses(prev => prev.map(course => course.id === id ? { ...course, [field]: value } : course))
  }

  function removeCourse(id) {
    setCourses(prev => prev.filter(course => course.id !== id))
  }

  function addCourse() {
    setCourses(prev => [...prev, newCourse()])
  }

  return (
    <div className="control_panel">
      <h2>Twoje przedmioty ({courses.length})</h2>
      <h2>Semestr</h2>
      <select value={term} onChange={e => setTerm(e.target.value)}>
        <option value="winter">Zimowy (winter)</option>
        <option value="summer">Letni (summer)</option>
      </select>
      {courses.map((course, idx) => (
        <div key={course.id} className="course_item">
          <div className="markers_header">
            <h4>Przedmiot {idx + 1}</h4>
            {courses.length > 1 && (
              <button onClick={() => removeCourse(course.id)} className="remove_btn">x</button>
            )}
          </div>
          <input
            type="text"
            placeholder="Tytuł przedmiotu"
            value={course.title}
            onChange={e => updateCourse(course.id, 'title', e.target.value)}
          />
          <textarea
            placeholder="Opis przedmiotu"
            rows={6}
            value={course.description}
            onChange={e => updateCourse(course.id, 'description', e.target.value)}
          />
        </div>
      ))}
      <button onClick={addCourse} className="add_btn">+ Dodaj przedmiot</button>
    </div>
  )
}

function ResultsPanel({ status, results, children }) {
  return (
    <div className="control_panel">
      {children}
      <h2 className="results_title">Wyniki</h2>
      {status && <p className="status">{status}</p>}
      {!results ? (
        <p className="no_markers">Brak wyników</p>
      ) : (
        Object.entries(results).map(([university, courses]) => (
          <div key={university}>
            <h4>{university}</h4>
            {Object.entries(courses).map(([studentTitle, matches]) => (
              <div key={studentTitle}>
                <p>{studentTitle}</p>
                <ul>
                  {matches.map((course, idx) => (
                    <li key={idx}>
                      <a href={course.url} target="_blank" rel="noreferrer">{course.title}</a>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        ))
      )}
    </div>
  )
}

function App() {
  const [mode, setMode] = useState('pipeline')
  const [link, setLink] = useState('')
  const [scope, setScope] = useState('all')
  const [switchLanguage, setSwitchLanguage] = useState(false)
  const [advanced, setAdvanced] = useState(ADVANCED_DEFAULTS)
  const [extra, setExtra] = useState(EXTRA_DEFAULTS)
  const [catalog, setCatalog] = useState('')
  const [catalogs, setCatalogs] = useState([])
  const [term, setTerm] = useState('winter')
  const [courses, setCourses] = useState([newCourse()])
  const [isRunning, setIsRunning] = useState(false)
  const [status, setStatus] = useState('')
  const [results, setResults] = useState(null)
  const [jobId, setJobId] = useState(null)

  useEffect(() => {
    fetch('/api/catalogs')
      .then(response => response.json())
      .then(data => setCatalogs(data))
      .catch(error => console.error('Błąd przy pobieraniu katalogów:', error))
  }, [])

  useEffect(() => {
    if (!jobId) return
    const interval = setInterval(async () => {
      try {
        const response = await fetch(`/api/status/${jobId}`)
        if (!response.ok) {
          throw new Error(`HTTP ${response.status}`)
        }
        const data = await response.json()
        if (data.state === 'error') {
          setStatus(`Błąd: ${data.error}`)
        } else {
          setStatus(STAGE_LABELS[data.state] || data.state)
        }
        if (data.state === 'done' || data.state === 'error') {
          setResults(data.results)
          setIsRunning(false)
          setJobId(null)
        }
      } catch (error) {
        console.error('Błąd przy sprawdzaniu statusu:', error)
      }
    }, 3000)
    return () => clearInterval(interval)
  }, [jobId])

  const coursesFilled = courses.every(course => course.title.trim() && course.description.trim())
  const advancedInvalid = mode === 'pipeline' && (hasErrors(ADVANCED_FIELDS, advanced) || hasErrors(EXTRA_FIELDS, extra))

  async function handleRun() {
    if (mode === 'pipeline' && !link.startsWith('http')) {
      alert('Link musi zaczynać się od http:// lub https://')
      return
    }
    if (advancedInvalid) {
      alert('Popraw wartości w ustawieniach zaawansowanych.')
      return
    }
    const titles = courses.map(course => course.title.trim())
    if (new Set(titles).size !== titles.length) {
      alert('Każdy przedmiot musi mieć inny tytuł.')
      return
    }
    setIsRunning(true)
    setResults(null)
    setStatus('Uruchamiam...')
    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          mode,
          link,
          catalog,
          domain_config: scope,
          switch_language: switchLanguage,
          beam: Number(advanced.beam),
          threshold: Number(advanced.threshold),
          margin: Number(advanced.margin),
          max_depth: Number(extra.max_depth),
          rerun_pages: Number(extra.rerun_pages),
          term,
          courses: courses.map(({ title, description }) => ({ title: title.trim(), description: description.trim() })),
        }),
      })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || `HTTP ${response.status}`)
      }
      setStatus(STAGE_LABELS.queued)
      setJobId(data.job_id)
    } catch (error) {
      console.error('Błąd przy uruchamianiu:', error)
      setStatus('Nie udało się uruchomić wyszukiwania.')
      setIsRunning(false)
    }
  }

  return (
    <div className="app">
      <h1 className="app_title">System Rekomendacji przedmiotów akademickich</h1>
      <div className="control_container">
        <UniversityPanel
          mode={mode}
          setMode={setMode}
          link={link}
          setLink={setLink}
          scope={scope}
          setScope={setScope}
          switchLanguage={switchLanguage}
          setSwitchLanguage={setSwitchLanguage}
          advanced={advanced}
          setAdvanced={setAdvanced}
          extra={extra}
          setExtra={setExtra}
          catalog={catalog}
          setCatalog={setCatalog}
          catalogs={catalogs}
        />
        <CoursesPanel courses={courses} setCourses={setCourses} term={term} setTerm={setTerm} />
        <ResultsPanel status={status} results={results}>
          <button onClick={handleRun} disabled={isRunning || !coursesFilled || (mode === 'pipeline' ? !link : !catalog)}>
            {isRunning ? 'Wyszukiwanie trwa...' : 'Uruchom'}
          </button>
        </ResultsPanel>
      </div>
    </div>
  )
}

export default App
