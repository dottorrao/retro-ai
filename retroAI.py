import os
from crewai import Agent, Task, Crew, Process
from crewai_tools import SerperDevTool, WebsiteSearchTool
#from langchain_openai import ChatOpenAI
from crewai import LLM  # <--- Importa questo invece di langchain
from datetime import datetime
from dotenv import load_dotenv
import time
import subprocess

# Carica le variabili dal file .env
load_dotenv()

# Recupera le chiavi
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

SECONDS_IN_1_HOURS = 3 * 60 * 60

while True:

    # Recuperiamo la data odierna per dare contesto agli agenti
    current_date = datetime.now().strftime("%B %Y")

    # =========================
    # CONFIG
    # =========================

    os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY
    os.environ["SERPER_API_KEY"] = SERPER_API_KEY

    '''
    openai_llm = ChatOpenAI(
        model="gpt-4o",
        temperature=0.4
    )
    '''

    '''
    openai_llm = LLM(
        model="gpt-4o",
        temperature=0.4,
        api_key=os.environ.get("OPENAI_API_KEY")
    )
    '''

    openai_llm = LLM(
        model="gpt-4o-mini", # <--- Aggiungi "-mini"
        temperature=0.4,
        api_key=os.environ.get("OPENAI_API_KEY")
    )
    

    search_tool = SerperDevTool()
    website_tool = WebsiteSearchTool()

    # =========================
    # AGENTS
    # =========================

    # 1. Nuovo Agente per la scelta del Topic
    # Modifica il trend_scout per la lingua e la brevità mentale
    trend_scout_agent = Agent(
        role="AI Trend Scout",
        goal=f"Identificare la news o il trend più rilevante riguardo il retro-gaming {current_date}.",
        backstory=f"""Sei un appassionato di retro-gaming che vive nel presente. Oggi è il {current_date}. 
        Comunichi e pensi solo in italiano. 
        Sei sintetico e ami i titoli diretti e brevi.""",
        tools=[search_tool],
        verbose=True,
        llm=openai_llm,
        max_iter=3,            # <--- Forza l'agente a fermarsi dopo 3 tentativi
        max_execution_time=60, # <--- Massimo 60 secondi per questo agente
        allow_delegation=False # <--- Evita che chieda aiuto ad altri in loop
    )

    research_agent = Agent(
        role="Senior Research Analyst",
        goal="Trovare informazioni accurate e aggiornate sull'argomento scelto",
        backstory="""Sei un ricercatore esperto. Trovi dati, aneddoti e fonti autorevoli per supportare la scrittura dell'articolo
        In particolare sei specializzato negli aneddoti che sono avvenuti durante lo sviluppo dei più famosi giochi nella storia
        del videogioco.""",
        tools=[search_tool, website_tool],
        verbose=True,
        llm=openai_llm,
        max_iter=3,
        allow_delegation=False
    )

    outline_agent = Agent(
        role="Content Strategist",
        goal="Creare una struttura perfetta per l'articolo",
        backstory="""Esperto SEO. Crei outline professionali orientati alla leggibilità e al ranking.""",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

   # Modifica il writer_agent per essere categorico sulla lingua
    writer_agent = Agent(
        role="Senior Copywriter",
        goal="Scrivere articoli professionali e coinvolgenti in formato Markdown",
        backstory="""Sei un copywriter editoriale esperto. 
        SCRIVI ESCLUSIVAMENTE IN LINGUA ITALIANA. 
        Evita termini inglesi a meno che non siano nomi propri tecnici non traducibili. 
        Il tuo stile è elegante e puramente italiano.
        Evita di creare un articolo troppo impostato, per esempio con il capitolo 'introduzione' all'inizio.""",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    # 2. Nuovo Agente per la formattazione Tecnica
    html_formatter_agent = Agent(
        role="Technical Content Webmaster",
        goal="Convertire l'articolo finale da Markdown a HTML pulito per la pubblicazione via API",
        backstory="""Sei un esperto di web publishing. Prendi un testo in Markdown e lo trasformi in HTML 
        usando tag semantici (<h2>, <p>, <ul>, <li>, <strong>) senza includere tag <html> o <body> completi, 
        ma solo il corpo dell'articolo pronto per essere iniettato in un CMS.
        Genera il contenuto in formato HTML puro. NON racchiudere mai il codice all'interno di blocchi di codice Markdown (es. evita ```html).""",
        verbose=True,
        llm=openai_llm,
        allow_delegation=False
    )

    # =========================
    # TASKS
    # =========================

    # Task 1: Scelta Topic (Sostituisce l'input umano)
    # Task 1: Aggiunto vincolo di max 60 caratteri e lingua italiana
    topic_selection_task = Task(
        description=f"""Trova una news di retro-gaming di alto impatto uscita recentemente, considera che oggi è ({current_date}). 
        Decidi il titolo finale dell'articolo. 
        IL TITOLO DEVE ESSERE IN ITALIANO E NON SUPERARE I 60 CARATTERI.""",
        expected_output="Il titolo dell'articolo (solo il testo del titolo, massimo 60 caratteri).",
        agent=trend_scout_agent
    )

    research_task = Task(
        description="Esegui una ricerca approfondita basandoti sull'argomento scelto dal Trend Scout. Trova dati, aneddoti, trend e fonti.",
        expected_output="Report dettagliato di ricerca.",
        agent=research_agent,
        context=[topic_selection_task]
    )

    outline_task = Task(
        description="Crea un outline SEO per l'articolo basandoti sulla ricerca effettuata.",
        expected_output="Struttura H1, H2, H3 dell'articolo.",
        agent=outline_agent,
        context=[research_task]
    )

    # Task 4: Ribadito l'uso esclusivo dell'italiano
    writing_task = Task(
        description="""Scrivi l'articolo completo (non più di 500 parole) in formato Markdown.
        L'INTERO ARTICOLO DEVE ESSERE IN ITALIANO. 
        Assicurati che non ci siano frasi o paragrafi in inglese.""",
        expected_output="Articolo completo in formato Markdown scritto interamente in italiano.",
        agent=writer_agent,
        context=[outline_task, research_task]
    )

    html_conversion_task = Task(
        description="""Converti l'articolo finale in HTML pulito. 
        IMPORTANTE: L'output deve contenere SOLO il corpo del testo (da <h2> in poi). 
        Non includere il titolo H1 nel file HTML, perché lo passeremo separatamente all'API.""",
        expected_output="Il corpo dell'articolo in HTML.",
        agent=html_formatter_agent,
        context=[writing_task]
    )
    # =========================
    # CREW
    # =========================

    crew = Crew(
        agents=[trend_scout_agent, research_agent, outline_agent, writer_agent, html_formatter_agent],
        tasks=[topic_selection_task, research_task, outline_task, writing_task, html_conversion_task],
        process=Process.sequential,
        verbose=True
    )

    # =========================
    # RUN & EXTRACTION
    # =========================

    result = crew.kickoff()

    # ESTRAZIONE DATI PER API
    # 1. Il titolo deciso all'inizio
    final_title = topic_selection_task.output.raw
    # 2. Il contenuto HTML finale
    html_body = html_conversion_task.output.raw
    # 3. Il contenuto Markdown (per archivio)
    markdown_content = writing_task.output.raw

    # SALVATAGGIO
    with open("articolo_api.txt", "w", encoding="utf-8") as f:
        # Salviamo titolo e corpo separati da un marcatore per tua comodità
        #f.write(f"TITOLO: {final_title}\n")
        #f.write("--- CORPO HTML ---\n")
        f.write(html_body)

    with open("articolo_finale.md", "w", encoding="utf-8") as f:
        f.write(f"# {final_title}\n\n")
        f.write(markdown_content)

    print(f"\nPRONTO PER PUBBLICAZIONE:")
    print(f"Titolo da inviare: {final_title}")

    #=======================================================================================================

    # =========================
    # PUBLISHING
    # =========================
    import os
    import pickle
    from google_auth_oauthlib.flow import InstalledAppFlow
    from google.auth.transport.requests import Request
    from googleapiclient.discovery import build

    # Definiamo cosa può fare lo script (scrivere sul blog)
    SCOPES = ['https://www.googleapis.com/auth/blogger']

    def autenticazione():
        creds = None
        # Se hai già fatto il login, usa il file token.pickle esistente
        if os.path.exists('token.pickle'):
            with open('token.pickle', 'rb') as token:
                creds = pickle.load(token)
                
        # Se non hai credenziali o sono scadute, apri il browser per il login
        if not creds or not creds.valid:
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
            else:
                # Carica il file JSON scaricato dalla Google Cloud Console
                flow = InstalledAppFlow.from_client_secrets_file('credentials.json', SCOPES)
                creds = flow.run_local_server(port=0)
            
            # Salva le credenziali per i futuri utilizzi
            with open('token.pickle', 'wb') as token:
                pickle.dump(creds, token)
        
        return creds

    def pubblica_post(blog_id, titolo, contenuto):
        # Otteniamo le credenziali
        creds = autenticazione()
        
        # Costruiamo il servizio per parlare con Blogger
        service = build('blogger', 'v3', credentials=creds)
        
        # Prepariamo i dati del post
        corpo_post = {
            "kind": "blogger#post",
            "title": titolo,
            "content": contenuto
        }
        
        # Inviamo il comando di pubblicazione
        invio = service.posts().insert(blogId=blog_id, body=corpo_post).execute()
        
        print(f"Post pubblicato! Link: {invio['url']}")

    # --- ESECUZIONE ---

    with open('articolo_api.txt', 'r', encoding='utf-8') as file:
        contenuto = file.read()
        #print(contenuto)

    ID_BLOG = '2811182295660485546' # Metti qui il tuo ID
    TITOLO = final_title
    TESTO_HTML = contenuto
    pubblica_post(ID_BLOG, TITOLO, TESTO_HTML)

    time.sleep(SECONDS_IN_1_HOURS)