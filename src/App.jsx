import React from 'react';

const EDA_IMAGES = [
  { src: '/eda/01_class_distribution.png', title: 'Class Distribution', desc: 'Sample sizes balanced across Attack Types' },
  { src: '/eda/02_protocol_distribution.png', title: 'Protocol Distribution', desc: 'Top 10 Protocols utilized in the attacks' },
  { src: '/eda/03_packet_length_distribution.png', title: 'Packet Lengths', desc: 'Distribution histogram of packet lengths in bytes' },
  { src: '/eda/04_packet_length_boxplot.png', title: 'Packet Length Outliers', desc: 'Boxplot revealing variance across flood types' },
  { src: '/eda/05_destination_ports.png', title: 'Destination Ports', desc: 'Most targeted ports across the smart home network' },
  { src: '/eda/06_top_source_ips.png', title: 'Top Source IPs', desc: 'Identifying malicious IP addresses initiating the traffic' },
  { src: '/eda/07_correlation_heatmap.png', title: 'Feature Correlation', desc: 'Heatmap showing relationships between numerical features' }
];

const RESULT_IMAGES = [
  { src: '/results/01_confusion_matrix.png', title: 'Confusion Matrix', desc: 'Raw prediction totals across the test set' },
  { src: '/results/02_confusion_matrix_normalized.png', title: 'Normalized Performance', desc: 'Class-wise true positive rates (near perfect)' },
  { src: '/results/03_feature_importance.png', title: 'Feature Importances', desc: 'Which network traits matter most to the Random Forest model' },
  { src: '/results/04_per_class_metrics.png', title: 'Per-Class Metrics', desc: 'Precision, Recall, and F1-Scores' }
];

function GallerySection({ title, subtitle, items }) {
  return (
    <section className="section container">
      <div className="section-header fade-in">
        <h2 className="section-title">{title}</h2>
        <p className="section-subtitle">{subtitle}</p>
      </div>
      <div className="gallery-grid fade-in delay-2">
        {items.map((item, idx) => (
          <div className="gallery-card" key={idx}>
            <div className="gallery-image-wrapper">
              <img src={item.src} alt={item.title} className="gallery-image" />
            </div>
            <div className="gallery-info">
              <h3 className="gallery-title">{item.title}</h3>
              <p className="gallery-desc">{item.desc}</p>
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}

function App() {
  return (
    <main>
      <section className="hero container">
        <div className="hero-badge fade-in">Machine Learning Analysis</div>
        <h1 className="fade-in delay-1">DDoS Attack Classification on Smart Home Devices</h1>
        <p className="fade-in delay-2">
          An interactive exploratory overview and performance evaluation on the 
          <strong> UCM_FibIoT2024 dataset</strong>, achieving state-of-the-art inference results.
        </p>
        
        <div className="stats-grid fade-in delay-3">
          <div className="stat-card blue">
            <div className="stat-value">4.0<span style={{ fontSize: '1.5rem'}}>GB</span></div>
            <div className="stat-label">Total Target Traffic</div>
          </div>
          <div className="stat-card green">
            <div className="stat-value">3</div>
            <div className="stat-label">Attack Classes Filtered</div>
          </div>
          <div className="stat-card red">
            <div className="stat-value">44<span style={{ fontSize: '1.5rem'}}>M+</span></div>
            <div className="stat-label">Network Packets Processed</div>
          </div>
        </div>
      </section>

      <GallerySection 
        title="Exploratory Data Analysis" 
        subtitle="Visualizing the anatomy of HTTP, ICMP, and SYN flood attacks targeting the Fibaro Home Center 3 IoT device."
        items={EDA_IMAGES} 
      />

      <section className="section container">
        <div className="highlight-box fade-in">
          <h2 className="highlight-title">Random Forest Classifier Results</h2>
          <p style={{ color: "var(--text-muted)", fontSize: '1.1rem' }}>
            Through strategic sampling, heuristic labeling, and feature engineering, 
            the model achieved near-perfect accuracy across local network telemetry:
          </p>
          <div className="highlight-metric">99.81%</div>
          <p style={{ color: "var(--text-muted)" }}>Overall Evaluation Accuracy</p>
        </div>

        <GallerySection 
          title="Performance Diagnostics" 
          subtitle="A detailed graphical breakdown of the model's predictive matrices and feature emphasis."
          items={RESULT_IMAGES} 
        />
      </section>

      <footer>
        <div className="container">
          <p>&copy; {new Date().getFullYear()} Security Data Solutions. Built for UCM_FibIoT2024 Analysis.</p>
        </div>
      </footer>
    </main>
  );
}

export default App;
