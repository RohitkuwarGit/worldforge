export default function App() {
  const status = 'Disconnected'
  const fps = 0
  const latency = '--'
  const lastAction = 'NOOP'

  return <main className="shell">
    <header className="topbar">
      <div className="logo">W</div><div><b>WORLDFORGE</b><small>ACTION-CONDITIONED WORLD SIMULATOR</small></div>
      <div className={`status ${status === 'Connected' ? 'online' : ''}`}>● {status}</div>
    </header>
    <section className="intro">
      <div><p className="eyebrow">INTERACTIVE PLAYGROUND</p><h1>Explore a world.<br/><span>One action at a time.</span></h1>
      <p className="description">Control the simulator with your keyboard and watch the video arrive through a real-time WebRTC stream.</p></div>
      <div className="role">MEMBER 03 · STREAMING & UI</div>
    </section>
    <section className="dashboard">
      <div className="panel">
        <div className="panel-head">LIVE WORLD <small>VIDEO STREAM</small></div>
        <div className="video-wrap">
          <video autoPlay playsInline muted />
          {status !== 'Connected' && <div className="placeholder"><strong>World stream is waiting</strong><span>Click Connect to start the demo</span></div>}
        </div>
        <div className="video-foot">LAST ACTION: <b>{lastAction}</b><span>STREAM: {status.toUpperCase()}</span></div>
      </div>
      <aside>
        <div className="panel controls">
          <div className="panel-head">CONTROLS <small>W A S D</small></div>
          <p>Use your keyboard or tap a direction.</p>
          <div className="dpad">
            <button className="up">W</button>
            <button>A</button>
            <button>S</button>
            <button>D</button>
          </div>
          <button className="stop">STOP / NOOP</button>
          <div className="buttons"><button className="connect">Connect</button><button className="disconnect">Disconnect</button></div>
        </div>
        <div className="panel metrics">
          <div className="panel-head">PERFORMANCE <small>LIVE METRICS</small></div>
          <div className="metric-row"><div><strong>{fps}</strong><small>Browser FPS</small></div><div><strong>{latency}</strong><small>Action round trip</small></div></div>
          <p>FPS is browser animation cadence. Latency is measured until the backend acknowledges an action.</p>
        </div>
      </aside>
    </section>
  </main>
}
