# Rezultātu interpretācija

## Kas ir šie dati un no kurienes tie nāk?

`titanic.csv` ir publiska datu kopa par kuģa "Titanic" pasažieriem.
Katras rindas mērķis ir `Survived` (0/1) — vai pasažieris izdzīvoja.
Avots: skaties `AVOTS.txt` (CSV no GitHub repozitorija).

## Kas ar datiem bija nepareizi un ko tu ar tiem izdarīji?

`01_tirisana.py` izvadē:

- Dublikāti: izmeta `0` rindas.
- Trūkstošās vērtības: aizpildīja `Age(177)` ar mediānu, `Embarked(2)` ar modu (biežāko vērtību), `Fare(0)` nemainījās.
- Tukšās vērtības obligātajās kolonnās: izmeta `0` rindas.
- Noņemtās kolonnas: `PassengerId`, `Name`, `Ticket`, `Cabin` (ID/augsta kardinalitāte vai pārāk daudz trūkstošu vērtību).

Rindu skaits:

- sākumā: `891`
- beigās (`tirs.csv`): `891`

## Ko modelis prognozē un cik labi?

`02_modelis.py` apmāca `RandomForestClassifier` un prognozē `Survived`.

- Testa precizitāte (`accuracy`): `0.821`
- Bāzes līnija (vienmēr prognozē biežāko klasi `0`): `0.615`

Starpība ir ~`0.206`, tāpēc modelis ir jēdzīgi labāks par bāzes līniju.

## Kuras divas kolonnas izrādījās svarīgākās un vai tas ir loģiski?

Pēc iezīmju svarīguma:

1) `Sex`
2) `Fare`

Tas šķiet loģiski, jo uz "Titanic" izdzīvošanu stipri ietekmēja dzimums (sievietes biežāk evakuēja) un biļetes cena/klase (turīgākiem pasažieriem bija labākas iespējas tikt glābtiem).

## Atrodi vienu konkrētu rindu, kur modelis kļūdās

`02_modelis.py` piemērs no testa kopas:

```python
{'Pclass': 3, 'Sex': 'male', 'Age': 22.0, 'SibSp': 0, 'Parch': 0, 'Fare': 7.225, 'Embarked': 'C'}
```

- Patiesā klase: `1`
- Modeļa prognoze: `0`

Iespējams, modelis kļūdījās, jo šī rinda izskatās kā "tipisks" neizdzīvojušais (vīrietis, 3. klase, zema biļetes cena), bet realitātē pasažieris izdzīvoja (varbūt konkrēta situācija/veiksme, kuru šīs kolonnas neapraksta).

## Ko ar šo modeli NEDRĪKST darīt?

Nedrīkst šo modeli izmantot reāliem lēmumiem par cilvēku drošību vai evakuācijas prioritātēm, jo tas ir trenēts uz vēsturiskiem datiem ar spēcīgu sociālu aizspriedumu efektu (piem., "women and children first") un tas nav vispārināms uz citiem kuģiem/situācijām.

## Pašvērtējums (3 teikumi)

Izdevās izveidot pilnu plūsmu no datu ielādes līdz modeļa novērtēšanai un salīdzināšanai ar bāzes līniju.
Neizdevās padarīt interpretāciju "bagātāku" ar vairākām pazīmēm (piem., `Cabin` vai `Ticket`), jo tās bija pārāk nekārtīgas šim vienkāršajam darbam.
Nākamreiz pamēģinātu vairākus modeļus un pievienotu papildus metriku (piem., `precision/recall`) un kļūdu analīzi pa grupām.

