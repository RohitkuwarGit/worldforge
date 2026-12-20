import { useCallback, useEffect, useRef, useState } from 'react'

const BACKEND = import.meta.env.VITE_BACKEND_URL || 'http://localhost:8000'
export default function App() {
  const videoRef = useRef(null)
  const pcRef = useRef(null)
  const channelRef = useRef(null)
  const [status, setStatus] = useState('Disconnected')
  const fps = 0
  const latency = '--'
  const lastAction = 'NOOP'
  const [error, setError] = useState('')

  const disconnect = useCallback(() => {
    try { channelRef.current?.close() } catch {}
    try { pcRef.current?.close() } catch {}
    channelRef.current = null
    pcRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setStatus('Disconnected')
  }, [])

  const connect = async () => {
    setError('')
    setStatus('Connecting...')
    try {
      const pc = new RTCPeerConnection({ iceServers: [{ urls: 'stun:stun.l.google.com:19302' }] })
      pcRef.current = pc
      pc.addTransceiver('video', { direction: 'recvonly' })
      const channel = pc.createDataChannel('world-actions')
      channelRef.current = channel
      channel.onopen = () => setStatus('Connected')
      pc.ontrack = (event) => {
        if (videoRef.current) {
          videoRef.current.srcObject = event.streams[0]
          videoRef.current.play().catch(() => {})
        }
      }
      pc.onconnectionstatechange = () => {
        if (pc.connectionState === 'connected') setStatus('Connected')
        else if (['failed', 'disconnected', 'closed'].includes(pc.connectionState)) setStatus(pc.connectionState)
      }
      const offer = await pc.createOffer()
      await pc.setLocalDescription(offer)
      await waitForIce(pc)
      const response = await fetch(`${BACKEND}/offer`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ sdp: pc.localDescription.sdp, type: pc.localDescription.type })
      })
      if (!response.ok) throw new Error(`Backend returned ${response.status}`)
      await pc.setRemoteDescription(await response.json())
    } catch (err) {
      setError(`${err.message}. Make sure the Python backend is running on port 8000.`)
      setStatus('Connection failed')
      disconnect()
    }
  }

  useEffect(() => () => {
    try { channelRef.current?.close() } catch {}
    try { pcRef.current?.close() } catch {}
  }, [])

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
    {error && <div className="error">{error}</div>}
    <section className="dashboard">
      <div className="panel">
        <div className="panel-head">LIVE WORLD <small>VIDEO STREAM</small></div>
        <div className="video-wrap">
          <video ref={videoRef} autoPlay playsInline muted />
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
          <div className="buttons"><button className="connect" onClick={connect} disabled={status === 'Connecting...' || status === 'Connected'}>Connect</button><button className="disconnect" onClick={disconnect}>Disconnect</button></div>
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

function waitForIce(pc) {
  if (pc.iceGatheringState === 'complete') return Promise.resolve()
  return new Promise(resolve => {
    const timeout = setTimeout(resolve, 4000)
    const check = () => {
      if (pc.iceGatheringState === 'complete') {
        clearTimeout(timeout)
        pc.removeEventListener('icegatheringstatechange', check)
        resolve()
      }
    }
    pc.addEventListener('icegatheringstatechange', check)
  })
}
