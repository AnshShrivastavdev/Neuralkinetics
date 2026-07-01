import { useState, useCallback, useRef, useEffect } from 'react';
import { motion, AnimatePresence } from 'motion/react';
import './HeroSection.css';

const ease = [0.16, 1, 0.3, 1];

// Prosthetic / Robotic hand image
const HAND_IMG = 'https://images.unsplash.com/photo-1485827404703-89b55fcc595e?w=800&q=80&auto=format';

export default function HeroSection() {
  const [cameraOpen, setCameraOpen] = useState(false);
  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState(null);
  const openCamera = useCallback(async () => {
    setCameraOpen(true);
    setCameraReady(false);
    setCameraError(null);

    try {
      const response = await fetch('http://localhost:8000/launch', { method: 'POST' });
      if (!response.ok) throw new Error('Launch request failed');
      setCameraReady(true);
    } catch (err) {
      console.error('Camera error:', err);
      setCameraError('Could not connect to backend server. Please verify uvicorn is running.');
    }
  }, []);

  const closeCamera = useCallback(async () => {
    try {
      await fetch('http://localhost:8000/close', { method: 'POST' });
    } catch (err) {
      console.error('Error closing camera:', err);
    }
    setCameraOpen(false);
    setCameraReady(false);
    setCameraError(null);
  }, []);

  useEffect(() => {
    const handleKey = (e) => {
      if (e.key === 'Escape' && cameraOpen) closeCamera();
    };
    window.addEventListener('keydown', handleKey);
    return () => window.removeEventListener('keydown', handleKey);
  }, [cameraOpen, closeCamera]);

  useEffect(() => {
    return () => {
      // Release camera resources on backend ONLY when component unmounts
      fetch('http://localhost:8000/close', { method: 'POST' }).catch(() => {});
    };
  }, []);

  return (
    <>
      <section className="hero">
        
        {/* Left Content */}
        <motion.div 
          className="hero-content-left"
          initial={{ x: -20, opacity: 0 }}
          animate={{ x: 0, opacity: 1 }}
          transition={{ duration: 0.8, delay: 0.2, ease }}
        >
          <div className="hero-tag">Gesture-Controlled 3D Modeling →</div>
          <h1 className="hero-heading">
            Draw in Air,<br />
            Build in 3D.
          </h1>
          <p className="hero-subtitle">
            Your index finger becomes the pen. Trace shapes and watch them convert into 3D meshes instantly.
          </p>
          <button className="hero-btn" onClick={openCamera}>
            Create & Simulate →
          </button>
        </motion.div>

        {/* Centered Robotic Hand */}
        <motion.div 
          className="hero-center-content"
          initial={{ y: 20, opacity: 0, scale: 0.95 }}
          animate={{ y: 0, opacity: 1, scale: 1 }}
          transition={{ duration: 1, delay: 0.4, ease }}
        >
          <div className="hero-hand-backdrop" />
          <div className="hero-hand-wrapper">
            <video 
              src="https://d8j0ntlcm91z4.cloudfront.net/user_38xzZboKViGWJOttwIXH07lWA1P/hf_20260508_215831_c6a8989c-d716-4d8d-8745-e972a2eec711.mp4"
              className="hero-hand-video" 
              autoPlay
              muted
              loop
              playsInline
              disablePictureInPicture
              controlsList="nodownload noplaybackrate nofullscreen"
              onContextMenu={(e) => e.preventDefault()}
            />
          </div>
        </motion.div>

      </section>

      {/* How It Works Section */}
      <section className="how-it-works" id="how-it-works">
        <motion.div
          className="hiw-header"
          initial={{ y: 24, opacity: 0 }}
          whileInView={{ y: 0, opacity: 1 }}
          viewport={{ once: true, margin: '-80px' }}
          transition={{ duration: 0.8, ease }}
        >
          <p className="hiw-label">How It Works</p>
          <h2 className="hiw-title">From Gesture to Geometry</h2>
        </motion.div>

        <div className="hiw-steps">
          {/* Step 1 */}
          <motion.div
            className="hiw-step"
            initial={{ y: 30, opacity: 0 }}
            whileInView={{ y: 0, opacity: 1 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ delay: 0.1, duration: 0.7, ease }}
          >
            <span className="hiw-step-number">1</span>
            <h3 className="hiw-step-title">Launch Camera</h3>
            <p className="hiw-step-desc">
              Click the button to activate your webcam. MediaPipe detects 21 hand landmarks in real-time at 30fps.
            </p>
          </motion.div>

          {/* Step 2 */}
          <motion.div
            className="hiw-step"
            initial={{ y: 30, opacity: 0 }}
            whileInView={{ y: 0, opacity: 1 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ delay: 0.2, duration: 0.7, ease }}
          >
            <span className="hiw-step-number">2</span>
            <h3 className="hiw-step-title">Draw in the Air</h3>
            <p className="hiw-step-desc">
              Extend your index finger and trace any shape. A smoothed trail follows your fingertip with zero jitter.
            </p>
          </motion.div>

          {/* Step 3 */}
          <motion.div
            className="hiw-step"
            initial={{ y: 30, opacity: 0 }}
            whileInView={{ y: 0, opacity: 1 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ delay: 0.3, duration: 0.7, ease }}
          >
            <span className="hiw-step-number">3</span>
            <h3 className="hiw-step-title">Auto 3D Conversion</h3>
            <p className="hiw-step-desc">
              Close your shape and it auto-converts: squares become cubes, circles become spheres, triangles become pyramids.
            </p>
          </motion.div>

          {/* Step 4 */}
          <motion.div
            className="hiw-step"
            initial={{ y: 30, opacity: 0 }}
            whileInView={{ y: 0, opacity: 1 }}
            viewport={{ once: true, margin: '-60px' }}
            transition={{ delay: 0.4, duration: 0.7, ease }}
          >
            <span className="hiw-step-number">4</span>
            <h3 className="hiw-step-title">Rotate & Move</h3>
            <p className="hiw-step-desc">
              Open your palm to rotate the 3D object in any direction. Pinch to grab and move it using quaternion math.
            </p>
          </motion.div>
        </div>
      </section>

      {/* Camera Modal */}
      <AnimatePresence>
        {cameraOpen && (
          <motion.div
            className="camera-overlay"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.35, ease }}
          >
            <div className="camera-header">
              <div className="camera-mode-label">
                <span className="camera-mode-dot" />
                Create & Simulate Mode
              </div>
              <button className="camera-close-btn" onClick={closeCamera}>✕</button>
            </div>

            <motion.div
              className="camera-feed-container"
              initial={{ scale: 0.92, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.92, opacity: 0 }}
              transition={{ duration: 0.5, ease }}
            >
              {cameraError ? (
                <div className="camera-placeholder">
                  <p>{cameraError}</p>
                </div>
              ) : !cameraReady ? (
                <div className="camera-placeholder">
                  <div className="camera-placeholder-spinner" />
                  <p>Initializing camera...</p>
                </div>
              ) : (
                <img
                  src="http://localhost:8000/video_feed"
                  className="camera-feed"
                  alt="Gesture Control Feed"
                  onError={() => setCameraError('Connection to backend camera stream lost.')}
                />
              )}
            </motion.div>

            <motion.div
              className="camera-instructions"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: 0.6, duration: 0.5 }}
            >
              <p>
                <span>Index finger</span> to draw · <span>Open palm</span> to rotate · <span>Pinch</span> to move · <span>ESC</span> to close
              </p>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </>
  );
}
