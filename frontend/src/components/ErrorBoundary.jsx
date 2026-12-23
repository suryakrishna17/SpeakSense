import { Component } from "react";
import { AlertTriangle, RotateCcw } from "lucide-react";

export default class ErrorBoundary extends Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, message: "" };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, message: error?.message || "An unexpected UI error occurred." };
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="shell" style={{ paddingTop: 64 }}>
          <div className="panel empty-state">
            <div className="empty-icon">
              <AlertTriangle size={24} color="#b91c1c" />
            </div>
            <h1 className="section-heading">Something went wrong</h1>
            <p style={{ fontSize: 13.5, color: "var(--ink-secondary)", maxWidth: 440 }}>
              {this.state.message}
            </p>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => window.location.reload()}
            >
              <RotateCcw size={15} />
              <span>Reload SpeakSense</span>
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}
