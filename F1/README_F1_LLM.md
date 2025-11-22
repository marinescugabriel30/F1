
Livrabile
- Notebook Jupyter/Colab
- Fișier CSV cu predicțiile (Top 10 sau probabilități puncte)
- Grafic (bar chart / pie chart cu probabilități)
- Mic output de LLM (explicații generate pentru top 3 piloți sau Q&A pe un circuit)

Pași principali
1. Date de intrare  
   - Folosiți CSV-ul pus la dispoziție sau API-urile (Ergast/FastF1).  
   - Date minime: driver, team, grid, puncte, rezultate anterioare.

2. Preprocesare  
   - Curățați datele.  
   - Features posibile: grid, formă ultimele 5 curse, puncte echipă, DNFs %, circuit form.

3. Model numeric
   - Alegeți un model ML simplu (Logistic Regression, Random Forest, XGBoost).  
   - Predicție: probabilitatea de a termina în **Top 10** (da/nu) sau poziția finală.

4. Predicție finală
   - Generați clasamentul estimat pentru cursa indicată.  
   - Salvați rezultatele într-un CSV + grafic.

5. LLM componentă
   - Alegeți una din variante:
     - Prompting simplu cu `flan-t5-small`
     - RAG minimal (Q&A pe un mini-corpus despre circuite)
     - LoRA fine-tune mic (opțional)
   - Output: explicații pentru predicții sau răspunsuri la întrebări despre circuit.

6. Prezentare scurtă
   - Explicați 5–7 rânduri despre abordarea voastră.  
   - Scrieți 1 limitare (ex. meteo, safety car, DNF imprevizibil).  

Bonus 
- Comparați două modele.  
- Simulați 1.000 de curse (Monte Carlo).  
- Integrați meteo/compound-uri.  




- Python ≥ 3.10, librării: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `transformers`, `sentence-transformers`, `peft`  
- Model LLM recomandat: `google/flan-t5-small` (mic, rulează pe CPU)
