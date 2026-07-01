import { motion } from 'motion/react';
import './Navbar.css';

const ease = [0.16, 1, 0.3, 1];

export default function Navbar() {
  return (
    <motion.nav
      className="navbar"
      initial={{ y: -20, opacity: 0 }}
      animate={{ y: 0, opacity: 1 }}
      transition={{ duration: 0.8, ease }}
    >
      {/* Logo */}
      <div className="nav-logo">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="none">
          <rect x="2" y="2" width="20" height="20" rx="4" fill="black" />
          <path d="M6 18L18 6" stroke="white" strokeWidth="3" strokeLinecap="round" />
        </svg>
      </div>

      {/* Centered Pill */}
      <div className="nav-pill">
        <button className="nav-link">Story</button>
        <button className="nav-link">Products</button>
        <button className="nav-link">Help</button>
        <button className="nav-link">Support</button>
      </div>
    </motion.nav>
  );
}
