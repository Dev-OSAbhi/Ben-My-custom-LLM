import styles from './AboutSection.module.css';

/**
 * Below-the-fold semantic overview and FAQ section for the home screen.
 * Keeps the hero chat composer centered above the fold while providing
 * structured headings, internal anchor links, and crawlable documentation.
 */
export function AboutSection() {
  return (
    <section className={styles.aboutSection} aria-labelledby="overview-heading">
      <nav className={styles.anchorNav} aria-label="Page sections">
        <a href="#overview-heading" className={styles.anchorLink}>
          Overview
        </a>
        <a href="#capabilities-heading" className={styles.anchorLink}>
          Capabilities
        </a>
        <a href="#faq-heading" className={styles.anchorLink}>
          FAQ
        </a>
      </nav>

      <div className={styles.block}>
        <h2 id="overview-heading" className={styles.sectionTitle}>
          About Ben — Custom LLM Studio
        </h2>
        <p className={styles.paragraph}>
          Ben is an end-to-end language-model engineering studio built around a decoder-only
          Transformer trained from random initialization in PyTorch. Rather than wrapping a
          third-party API, every stage—tokenizer training, pretraining, instruction tuning, and
          streaming inference—runs on a custom stack.
        </p>
      </div>

      <div className={styles.block}>
        <h2 id="capabilities-heading" className={styles.sectionTitle}>
          Core Architecture &amp; Capabilities
        </h2>
        <div className={styles.grid}>
          <article className={styles.card}>
            <h3 className={styles.cardTitle}>Multi-Checkpoint Switching</h3>
            <p className={styles.cardText}>
              Compare pretrained base models and instruction-tuned checkpoints directly from the
              header selector.
            </p>
          </article>
          <article className={styles.card}>
            <h3 className={styles.cardTitle}>Real-Time Token Streaming</h3>
            <p className={styles.cardText}>
              Responses stream progressively as tokens are generated, with instant stop controls
              whenever you need to interrupt.
            </p>
          </article>
          <article className={styles.card}>
            <h3 className={styles.cardTitle}>Persistent Chat History</h3>
            <p className={styles.cardText}>
              Revisit previous conversations, continue multi-turn context, or clean up old threads
              from the sidebar.
            </p>
          </article>
        </div>
      </div>

      <div className={styles.block}>
        <h2 id="faq-heading" className={styles.sectionTitle}>
          Frequently Asked Questions
        </h2>
        <div className={styles.faqList}>
          <article className={styles.faqItem}>
            <h3 className={styles.faqQuestion}>What is Ben LLM Studio?</h3>
            <p className={styles.faqAnswer}>
              Ben LLM Studio is a custom language-model engineering project featuring a decoder-only
              Transformer trained from random initialization in PyTorch, served through FastAPI
              with real-time token streaming.
            </p>
          </article>
          <article className={styles.faqItem}>
            <h3 className={styles.faqQuestion}>
              Can I switch between different model checkpoints?
            </h3>
            <p className={styles.faqAnswer}>
              Yes. Use the model selector in the chat header to switch between available pretrained
              and instruction-tuned checkpoints for new conversations.
            </p>
          </article>
          <article className={styles.faqItem}>
            <h3 className={styles.faqQuestion}>Are my conversations saved in the sidebar?</h3>
            <p className={styles.faqAnswer}>
              Yes. Conversations are stored and listed in the collapsible Chats History sidebar so
              you can revisit or delete past threads anytime.
            </p>
          </article>
        </div>
      </div>
    </section>
  );
}
