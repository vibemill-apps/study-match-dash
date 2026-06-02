import os
import json
import random
from flask import Flask, render_template, request, session, jsonify

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-change-in-production')

# ---------------------------------------------------------------------------
# Hardcoded catalog (slop tier with a touch of mean_good: TF-IDF inside the same file)
# Simulates a database, no SQLite for portability
# ---------------------------------------------------------------------------

STUDY_TECHNIQUES = [
    {
        "id": 1,
        "name": "Pomodoro Technique",
        "blurb": "Work in 25-minute focused bursts, then take a 5-minute break. Great for short attention spans.",
        "tags": ["short attention", "distracted", "procrastination", "breaks", "timer", "focus"],
        "peer_microhabit": "Students with your similar focus patterns report 30% more completion when using Pomodoro."
    },
    {
        "id": 2,
        "name": "Feynman Technique",
        "blurb": "Teach a concept to a child. If you can't explain it simply, you haven't understood it.",
        "tags": ["deep understanding", "conceptual", "verbal", "explain", "teach", "active learning"],
        "peer_microhabit": "Peer data: students who used Feynman scored 25% higher on conceptual exam questions."
    },
    {
        "id": 3,
        "name": "Active Recall",
        "blurb": "Close the book and retrieve what you just learned from memory. Proven to boost long-term retention.",
        "tags": ["memory", "retrieval", "self-test", "flashcards", "repetition", "analytic"],
        "peer_microhabit": "Spaced recall users retain 60% more after one week compared to passive re-reading."
    },
    {
        "id": 4,
        "name": "Spaced Repetition",
        "blurb": "Review material at increasing intervals. Optimizes memory with minimal time.",
        "tags": ["memory", "long-term", "planning", "scheduling", "analytic", "systematic"],
        "peer_microhabit": "Students with your learning style spend 40% less time on organic chemistry when they use spaced repetition."
    },
    {
        "id": 5,
        "name": "Mind Mapping",
        "blurb": "Draw relationships between ideas visually. Perfect for visual learners and big-picture thinkers.",
        "tags": ["visual", "big picture", "connections", "creative", "diagram", "nonlinear"],
        "peer_microhabit": "Visual learners who mind-map report 45% better recall of interconnected topics."
    },
    {
        "id": 6,
        "name": "Interleaving",
        "blurb": "Mix different topics or subjects in one study session. Builds flexibility and problem-solving.",
        "tags": ["variety", "multitopic", "flexible", "problem solving", "challenge", "advanced"],
        "peer_microhabit": "Advanced students who interleave see 20% improvement in transfer of knowledge."
    },
    {
        "id": 7,
        "name": "SQ3R Method",
        "blurb": "Survey, Question, Read, Recite, Review. A structured approach for dense textbooks.",
        "tags": ["textbook", "reading", "structured", "analytical", "systematic", "comprehension"],
        "peer_microhabit": "Systematic readers using SQ3R finish dense material 35% faster with same comprehension."
    },
    {
        "id": 8,
        "name": "Blurting",
        "blurb": "Write down everything you remember about a topic in a timed burst. Reveals gaps instantly.",
        "tags": ["self-assessment", "writing", "memory", "gap analysis", "fast", "reflection"],
        "peer_microhabit": "Students who blurt before exams catch gaps early and improve scores by half a letter grade."
    },
    {
        "id": 9,
        "name": "Cornell Note-Taking",
        "blurb": "Divide your page: cues, notes, summary. Best for linear thinkers who love structure.",
        "tags": ["note-taking", "organized", "linear", "cues", "summary", "lecture"],
        "peer_microhabit": "Organized note-takers using Cornell method report 50% less time re-reading before exams."
    },
    {
        "id": 10,
        "name": "Dual Coding",
        "blurb": "Combine words and visuals (diagrams, charts). Leverages both verbal and visual channels.",
        "tags": ["visual", "verbal", "combination", "diagram", "chart", "multimedia"],
        "peer_microhabit": "Students who dual-code remember 70% more after two weeks vs. text-only learners."
    }
]

# ---------------------------------------------------------------------------
# Simple rec engine: TF-IDF like (bag-of-words weighted by inverse frequency)
# ---------------------------------------------------------------------------

def _compute_tfidf_scores(user_tags, catalog):
    """Return list of (item, score) ranked by cosine similarity-ish.
       We do term-frequency in user tags vs catalog tags, with inverse doc frequency weighting."""
    if not user_tags:
        return [(item, 0) for item in catalog]
    
    # all tags across catalog for idf
    doc_count = len(catalog)
    idf = {}
    # ensure casing is normalized
    for item in catalog:
        seen = set()
        for t in item["tags"]:
            t = t.lower()
            if t not in seen:
                idf[t] = idf.get(t, 0) + 1
                seen.add(t)
    
    # tf for user tags (simple binary / frequency)
    user_tag_counts = {}
    for t in user_tags:
        t = t.lower().strip()
        if t:
            user_tag_counts[t] = user_tag_counts.get(t, 0) + 1
    
    scored = []
    for item in catalog:
        dot = 0.0
        item_tag_set = {t.lower() for t in item["tags"]}
        for tag, tf in user_tag_counts.items():
            if tag in item_tag_set:
                idf_val = doc_count / (1 + idf.get(tag, 0))  # plus-one smoothing
                dot += tf * idf_val
        # rough normalization by length of item tags (sqrt of sum squares of idf of item tags)
        item_norm = 0.0
        for t in item["tags"]:
            t = t.lower()
            idf_val = doc_count / (1 + idf.get(t, 0))
            item_norm += idf_val * idf_val
        item_norm = item_norm ** 0.5
        if item_norm == 0:
            item_norm = 1.0
        score = dot / item_norm
        scored.append((item, round(score, 4)))
    
    scored.sort(key=lambda x: -x[1])
    return scored

def recommend(user_tags, top_n=10):
    scored = _compute_tfidf_scores(user_tags, STUDY_TECHNIQUES)
    return scored[:top_n]

# ---------------------------------------------------------------------------
# Feedback memory (session-based persistence, banger-lite)
# ---------------------------------------------------------------------------

def _get_feedback_weights():
    """Return dict mapping technique id -> adjustment factor.
       Stored in session so it's per-user (no login)."""
    return session.get('feedback_weights', {})

def _adjust_recommendations_with_feedback(scored_list, feedback_weights):
    """Apply learned weights: liked items get a boost, disliked items get penalized."""
    adjusted = []
    for item, base_score in scored_list:
        fw = feedback_weights.get(str(item["id"]), 0)
        # fw positive if user liked, negative if disliked. magnitude +-0.5 per vote
        new_score = base_score + fw
        adjusted.append((item, round(new_score, 4)))
    adjusted.sort(key=lambda x: -x[1])
    return adjusted

@app.route('/', methods=['GET','POST'])
def index():
    recommended = []
    user_tags = []
    error = None
    
    if request.method == 'POST':
        raw = request.form.get('learning_tags', '')
        # parse comma-separated tags from text field
        user_tags = [t.strip().lower() for t in raw.split(',') if t.strip()]
        if not user_tags:
            error = "Please enter at least one learning trait or preference."
        else:
            scored = recommend(user_tags, top_n=10)
            # apply feedback weights from session
            fb = _get_feedback_weights()
            scored = _adjust_recommendations_with_feedback(scored, fb)
            # build result objects
            for item, score in scored:
                explanation = (
                    f"You might like **{item['name']}** because your preferences align with "
                    f"{' and '.join(item['tags'][:3])}. "
                    f"{item['peer_microhabit']}"
                )
                recommended.append({
                    'id': item['id'],
                    'name': item['name'],
                    'blurb': item['blurb'],
                    'score': score,
                    'explanation': explanation,
                    'tags': item['tags'],
                    'peer_microhabit': item['peer_microhabit']
                })
    
    return render_template('index.html',
                           recommended=recommended,
                           user_tags=','.join(user_tags),
                           error=error)

@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.get_json()
    item_id = str(data.get('id'))
    direction = data.get('direction')  # 'up' or 'down'
    fb = _get_feedback_weights()
    current = fb.get(item_id, 0)
    if direction == 'up':
        fb[item_id] = current + 0.5
    elif direction == 'down':
        fb[item_id] = current - 0.5
    else:
        return jsonify({'status': 'error', 'message': 'invalid direction'}), 400
    session['feedback_weights'] = fb
    return jsonify({'status': 'ok', 'new_weight': fb[item_id]})

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
# works
# good enough
# works
