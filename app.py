import streamlit as st
import pandas as pd
import joblib
import difflib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics.pairwise import cosine_similarity

# PAGE CONFIG
st.set_page_config(page_title="🎮 Steam Recommender", layout="wide")

# GAMING CSS (optimisé)
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0a0a0a 0%, #1a1a2e 50%, #16213e 100%); }
    [data-testid="stSidebar"] { 
        background: linear-gradient(to bottom, #0e1117, #1a1a2e);
        border-right: 2px solid #00ff88; box-shadow: 0 0 20px #00ff88;
    }
    h1, h2, h3 { color: #00ff88; text-shadow: 0 0 15px #00ff88; font-family: 'Courier New', monospace; }
    .stButton > button {
        background: linear-gradient(45deg, #ff00ff, #00ff88); color: #000; border: none;
        border-radius: 5px; padding: 12px 24px; font-weight: bold; box-shadow: 0 0 15px #ff00ff;
        transition: all 0.3s;
    }
    .stButton > button:hover { transform: scale(1.05); box-shadow: 0 0 25px #00ff88; }
    .stTextInput > div > div > input, .stSelectbox > div > div > select {
        background-color: #1a1a2e; border: 1px solid #00ff88; color: #fff; border-radius: 5px;
    }
    @keyframes glitch {
        0% { transform: translate(0); } 50% { transform: translate(-1px, 1px); } 100% { transform: translate(1px, -1px); }
    }
    h1:hover { animation: glitch 0.3s infinite alternate; }
</style>
""", unsafe_allow_html=True)

# GLITCH TITLE
st.markdown("""
<div class="glitch-title" data-text="🕹️ STEAM GAMING HUB">🕹️ STEAM GAMING HUB</div>
<style>
.glitch-title { font-size: 3rem; color: #00ff88; position: relative; text-shadow: 0 0 20px #00ff88;
    animation: flicker 2s infinite alternate; }
@keyframes flicker { 0%, 50% { opacity: 1; } 51%, 100% { opacity: 0.95; } }
</style>
""", unsafe_allow_html=True)

# SIDEBAR
st.sidebar.title("⚙️ Navigation")
mode = st.sidebar.radio("Choose Recommendation System:", 
                        ["🎯 Part 1: User-Based (Clustering)", "🔎 Part 2: Game-Based (Content)", "📊 Part 3:Dashboard"])

# LOAD PART 1 DATA (Phase 1-4)
@st.cache_data
def load_part1():
    df = joblib.load("df.pkl")
    user_features = joblib.load("user_features.pkl")
    return df, user_features

# LOAD PART 2 DATA
@st.cache_data
def load_part2():
    df_games = joblib.load("games_df.pkl")
    tfidf_matrix = joblib.load("tfidf_matrix.pkl")
    indices = joblib.load("indices.pkl")
    return df_games, tfidf_matrix, indices

# PART 1 (CLUSTERING) - PHASES 2-7 COMPLETES
if mode == "🎯 Part 1: User-Based (Clustering)":
    
    df, user_features = load_part1()
    cluster_names = {0: "🎮 Focused Casual", 1: "⚡ Core Gamers", 2: "💎 Hardcore Specialists", 3: "😴 Inactive Users"}
    
    # **PHASE 5-6: FILTRES AVANCÉS SIDEBAR**
    st.sidebar.subheader("🔧 Filtres Avancés")
    col1, col2 = st.sidebar.columns(2)
    min_hours = col1.slider("⏰ Min Heures/Jeu", 0, 200, 10)
    max_pop = col2.slider("📈 Max Popularité", 0, 2000, 1000)
    
    genres = st.sidebar.multiselect("🎨 Genres Préférés", 
                                   ["Action", "RPG", "Strategy", "Indie", "Casual", "Adventure", "Simulation"])
    cluster_focus = st.sidebar.selectbox("🎯 Cluster Focus", list(cluster_names.values()))
    
    @st.cache_data
    def compute_cluster_games(df, min_hours=10, max_pop=1000, genres=None):
        # Phase 6: Popular games per cluster avec filtres
        cluster_games = df[df['action'] == 'play'] \
            .groupby(['cluster', 'game_name'])['value'].sum().reset_index()
        
        game_popularity = df[df['action'] == 'play'].groupby('game_name')['value'].count()
        cluster_games = cluster_games.merge(game_popularity, on='game_name')
        cluster_games.columns = ['cluster', 'game_name', 'avg_playtime', 'popularity']
        cluster_games['score'] = cluster_games['avg_playtime'] * 0.7 + cluster_games['popularity'] * 0.3
        
        # FILTRES PHASES 2-6
        cluster_games = cluster_games[(cluster_games['avg_playtime'] >= min_hours) & 
                                    (cluster_games['popularity'] <= max_pop)]
        
        if genres:
            # Filtre genres (assume game_name contains genre info ou mapping séparé)
            genre_pattern = '|'.join(genres)
            cluster_games = cluster_games[cluster_games['game_name'].str.contains(genre_pattern, case=False, na=False)]
        
        return cluster_games.sort_values('score', ascending=False)
    
    cluster_games = compute_cluster_games(df, min_hours, max_pop, genres)
    
    def recommend_user(user_id, top_n=5, cluster_games=cluster_games):
        user_data = df[df['user_id'] == user_id]
        if user_data.empty:
            return None, None, None
        
        user_cluster = user_data['cluster'].iloc[0]
        played_games = set(user_data[user_data['action'] == 'play']['game_name'].tolist())
        
        # Filtre cluster focus
        cluster_subset = cluster_games[cluster_games['cluster'] == user_cluster].copy()
        cluster_subset = cluster_subset[~cluster_subset['game_name'].isin(played_games)]
        
        return user_cluster, cluster_subset['game_name'].head(top_n).tolist(), user_data
    
    # **PHASE 7: UI + DASHBOARD**
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("🎯 User-Based Reco")
        user_id_input = st.text_input("Enter User ID", value="128470551")
        
        if st.button("🚀 Generate Recommendations", use_container_width=True):
            try:
                user_id = int(user_id_input)
                cluster_id, recs, user_data = recommend_user(user_id)
                
                if cluster_id is None:
                    st.error("❌ User not found")
                else:
                    st.success("✅ Perfect match found!")
                    
                    # **PHASE 5: GAMER PROFILE**
                    st.markdown("---")
                    st.subheader("🎮 **Gamer Profile**")
                    st.metric("Cluster", cluster_names[cluster_id])
                    
                    if not user_data.empty:
                        total_hours = user_data[user_data['action'] == 'play']['value'].sum()
                        num_games = len(user_data[user_data['action'] == 'play']['game_name'].unique())
                        st.metric("⏰ Total Playtime", f"{total_hours:.0f} hours")
                        st.metric("🎮 Games Played", num_games)
                    
                    # **PHASE 6: RECOMMENDATIONS**
                    st.subheader("🔥 **Top Recommendations**")
                    for i, game in enumerate(recs[:5], 1):
                        st.markdown(f"**{i}. {game}**")
            
            except:
                st.error("❌ Invalid User ID")
    
    with col2:
        # **PHASE 5: VISUAL DASHBOARD**
        st.subheader("📊 **Cluster Analysis**")
        
        # Scatter plot user features (Phase 3 scaling)
        if 'total_hours' in user_features.columns and 'num_games' in user_features.columns:
            fig = px.scatter(user_features, x='total_hours', y='num_games', 
                           color='cluster', hover_data=['user_id'],
                           title="Player Clusters Distribution",
                           color_discrete_map={0: "#00ff88", 1: "#ff00ff", 2: "#ffff00", 3: "#888888"})
            st.plotly_chart(fig, use_container_width=True)
        
        # Cluster games bar chart
        top_clusters = cluster_games.groupby('cluster')['score'].sum().reset_index()
        fig2 = px.bar(top_clusters, x='cluster', y='score', 
                      title="Best Games per Cluster (Score)",
                      color='score', color_continuous_scale='Viridis')
        st.plotly_chart(fig2, use_container_width=True)

# PART 2 (CONTENT-BASED) - INCHANGÉ
elif mode == "🔎 Part 2: Game-Based (Content)":
    df_games, tfidf_matrix, indices = load_part2()
    game_list = sorted(df_games['name'].tolist())
    
    def get_similarity(idx):
        return cosine_similarity(tfidf_matrix[idx], tfidf_matrix).flatten()
    
    def recommend_game(game_name, top_n=5):
        game_name_clean = game_name.lower().strip()
        if game_name_clean not in indices:
            close = difflib.get_close_matches(game_name_clean, indices.index, n=3)
            return None, close
        
        idx = indices[game_name_clean]
        sim_scores = list(enumerate(get_similarity(idx)))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:20]
        game_indices = [i[0] for i in sim_scores]
        
        recommended = df_games.iloc[game_indices]
        recommended = recommended.sort_values(by='popularity_score', ascending=False)
        return recommended['name'].head(top_n).tolist(), None
    
    st.title("🔎 Game-Based Recommendation")
    st.write("Search for a game and get similar recommendations")
    
    selected_game = st.selectbox("🎮 Choose a game", game_list)
    
    if st.button("Recommend (Content-Based)", use_container_width=True):
        recs, suggestions = recommend_game(selected_game)
        if recs is None:
            st.error("Game not found")
            if suggestions:
                st.info(f"Did you mean: {', '.join(suggestions)}")
        else:
            st.success(f"Recommendations for: **{selected_game}**")
            st.subheader("🔥 Similar Games")
            for i, game in enumerate(recs, 1):
                st.markdown(f"**{i}. {game}**")

# NOUVELLE SECTION DASHBOARD
elif mode == "📊 Part 3:Dashboard":
    
    # Load data pour analytics
    df, user_features = load_part1()
    df_games, _, _ = load_part2()
    
    st.markdown("---")
    st.markdown("# 📊 **STEAM GAMING ANALYTICS**")
    st.markdown("**Complete overview of player behaviors & game performance**")
    
    # **OVERVIEW SECTION (Metrics)**
    col1, col2, col3, col4 = st.columns(4)
    
    total_users = df['user_id'].nunique()
    total_games = df['game_name'].nunique()
    total_play_df = df[df['action'] == 'play']
    total_hours = total_play_df['value'].sum()
    avg_playtime = total_play_df['value'].mean()
    
    with col1:
        st.metric("👥 Total Users", f"{total_users:,}")
    with col2:
        st.metric("🎮 Total Games", f"{total_games:,}")
    with col3:
        st.metric("⏰ Avg Playtime", f"{avg_playtime:.1f}h")
    with col4:
        st.metric("🌍 Total Hours", f"{total_hours/1000:.0f}K hours")
    
    st.markdown("---")
    
    # **ROW 1: TOP CHARTS**
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🏆 **Top 10 Most Played Games**")
        top_played = total_play_df.groupby('game_name')['value'].sum().nlargest(10).reset_index()
        top_played.columns = ['Game', 'Total Hours']
        fig1 = px.bar(top_played, x='Total Hours', y='Game', 
                      orientation='h', title="Most Played Games",
                      color='Total Hours', color_continuous_scale='Plasma')
        st.plotly_chart(fig1, use_container_width=True)
    
    with col2:
        st.subheader("📈 **Games Popularity**")
        game_pop = total_play_df.groupby('game_name').size().nlargest(15).reset_index()
        game_pop.columns = ['Game', 'Play Count']
        fig2 = px.bar(game_pop, x='Play Count', y='Game', 
                      orientation='h', title="Game Popularity",
                      color='Play Count', color_continuous_scale='Viridis')
        st.plotly_chart(fig2, use_container_width=True)
    
    # Si vous avez colonne 'genres' dans df_games:
    if 'genres' in df_games.columns:
        genre_stats = []
        for genre in ['Action', 'RPG', 'Strategy', 'Indie', 'Casual']:
            genre_games = df_games[df_games['genres'].str.contains(genre, case=False, na=False)]
            genre_playtime = total_play_df[total_play_df['game_name'].isin(genre_games['name'])]['value'].sum()
            genre_count = total_play_df[total_play_df['game_name'].isin(genre_games['name'])].shape[0]
            genre_stats.append({'Genre': genre, 'Total Playtime': genre_playtime, 'Play Sessions': genre_count})
        
        genre_df = pd.DataFrame(genre_stats)
        genre_df['Avg Playtime'] = genre_df['Total Playtime'] / genre_df['Play Sessions']
        
        col1, col2 = st.columns(2)
        with col1:
            fig5 = px.bar(genre_df, x='Genre', y='Total Playtime',
                         title="Playtime per Genre", color='Total Playtime')
            st.plotly_chart(fig5, use_container_width=True)
        
        with col2:
            fig6 = px.treemap(genre_df, path=['Genre'], values='Play Sessions',
                            title="Genre Popularity Tree", color='Avg Playtime')
            st.plotly_chart(fig6, use_container_width=True)
    