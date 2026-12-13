# Simularea Conducerii Autonome a unui Autovehicul folosind Algoritmi Evolutivi
Proiect realizat în cadrul disciplinei Inteligență Artificială, având ca scop explorarea și aplicarea algoritmilor evolutivi în dezvoltarea unor sisteme de conducere autonomă.

## Scopul proiectului
Proiectul urmărește utilizarea algoritmilor evolutivi pentru optimizarea comportamentului unui autovehicul în medii simulate, prin evaluarea și îmbunătățirea succesivă a soluțiilor candidate.

## Funcționalitățile autovehiculului

Autovehiculul din mediul simulat va dispune de un set de comenzi care permit controlul complet al deplasării și manevrelor acestuia. Printre actiunile disponibile se vor număra virajele la stânga și la dreapta, accelerarea, franarea si deplasarea în marsarier. De asemenea, se are în vedere implementarea unei funcții de claxon, care ar putea fi utilizată pentru avertizarea pietonilor in cazul în care acestia vor fi incluși în simulare. Disponibilitatea acestei ultime funcționalități va depinde de complexitatea implementării și de deciziile luate pe parcursul dezvoltarii proiectului.

## Scenarii de simulare

1. Parcare autonomă
Implementarea unui algoritm evolutiv destinat optimizării procesului de parcare autonomă a unui autovehicul într-un mediu 2D.

Obiective:
- Minimizarea numărului de manevre necesare efectuării parcării.
- Evitarea coliziunilor cu obstacolele și cu alte autovehicule, cu posibilitatea includerii pietonilor în simulare, în funcție de complexitatea implementării. Prezența pietonilor este subiect de modificare (subject to change) pe parcursul dezvoltării proiectului.
- Atingerea cu precizie a poziției finale de parcare, respectând orientarea necesară.


2. Conducere autonomă pe un circuit de curse

Implementarea unui algoritm evolutiv destinat optimizării conducerii autonome a unui autovehicul pe un circuit de tip Formula 1, caracterizat printr-o configurație variată a traseului, care include porțiuni drepte, curbe și intersecții.

Obiective:

- Parcurgerea integrală a circuitului fără părăsirea suprafeței pistei.

- Menținerea permanentă a tuturor celor patru roți în interiorul limitelor traseului.

- Adaptarea comportamentului de conducere la diferite configurații ale traseului (drumuri drepte, curbe de 90° și 180°, intersecții de tip 3-way și 4-way).

- Reglarea vitezei de deplasare prin utilizarea accelerației si franarii, în funcție de configurația traseului.
- 
- Mentinerea traiectoriei corespunzătoare in timpul efectuarii virajelor, fără depășirea limitelor pistei.

- Navigarea prin intersecții și alegerea corectă a direcției de deplasare în intersecțiile de tip 4-way.

- Minimizarea timpului necesar parcurgerii circuitului.

- Optimizarea comportamentului de conducere pentru obținerea unor performanțe cât mai bune.

Tehnologii utilizate
- Python – limbajul de programare utilizat pentru implementarea logicii aplicației și a algoritmilor evolutivi.
- Pygame – bibliotecă utilizată pentru dezvoltarea mediului grafic 2D și simularea comportamentului autovehiculului.

Mediul de simulare
Ambele scenarii sunt dezvoltate într-un mediu bidimensional, cu perspectivă top-down, care permite vizualizarea autovehiculului, a obstacolelor si a mediului în care acesta se deplasează.

Mediul simulat reprezinta cadrul în care soluțiile sunt evaluate, comparate și îmbunătățite succesiv prin intermediul algoritmilor evolutivi.

Instalare și rulare

Clonarea repository-ului:

```bash
git clone https://github.com/FilipAndrei2/ia-proiect.git
cd ia-proiect
```

Instalarea dependențelor:
```bash
pip install -r requirements.txt
```

Pornirea aplicației:
```bash
python main.py
```
