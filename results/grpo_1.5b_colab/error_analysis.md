# Error analysis: grpo_1.5b_colab

261 of 1,034 questions wrong. Types are explained in `src/text2sql/error_analysis.py`.

| Type | Total | Easy | Medium | Hard | Extra |
|---|---|---|---|---|---|
| wrong_tables | 69 | 7 | 26 | 15 | 21 |
| no_such_column | 50 | 0 | 13 | 16 | 21 |
| wrong_structure | 36 | 1 | 5 | 15 | 15 |
| wrong_filter | 27 | 2 | 13 | 8 | 4 |
| wrong_output | 19 | 5 | 9 | 0 | 5 |
| value_case | 16 | 4 | 7 | 5 | 0 |
| distinct | 13 | 6 | 4 | 1 | 2 |
| wrong_value | 10 | 2 | 4 | 1 | 3 |
| wrong_grouping | 7 | 1 | 4 | 1 | 1 |
| wrong_order_limit | 5 | 1 | 3 | 1 | 0 |
| no_such_table | 4 | 2 | 0 | 1 | 1 |
| ambiguous_column | 3 | 0 | 2 | 1 | 0 |
| syntax_error | 1 | 0 | 1 | 0 | 0 |
| other_error | 1 | 0 | 0 | 0 | 1 |

## Databases with the most errors

| Database | Wrong | Questions | Accuracy |
|---|---|---|---|
| world_1 | 67 | 120 | 44.2% |
| car_1 | 50 | 92 | 45.6% |
| student_transcripts_tracking | 24 | 78 | 69.2% |
| dog_kennels | 23 | 82 | 72.0% |
| wta_1 | 22 | 62 | 64.5% |
| pets_1 | 12 | 42 | 71.4% |
| network_1 | 11 | 56 | 80.4% |
| flight_2 | 9 | 80 | 88.8% |

## Examples

### wrong_tables (69)

**53** (pets_1, hard): Find the number of dog pets that are raised by female students (with sex F).

```sql
-- gold
SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T2.petid = T3.petid WHERE T1.sex = 'F' AND T3.pettype = 'dog'
-- predicted
SELECT count(*) FROM Pets AS T1 JOIN Student AS T2 ON T1.PetID = T2.StuID WHERE T2.sex = 'F' AND T1.pettype = 'dog'
```

**303** (cre_Doc_Template_Mgt, medium): What is the document id, template id and description for document named "Robbin CV"?

```sql
-- gold
SELECT document_id , template_id , Document_Description FROM Documents WHERE document_name = "Robbin CV"
-- predicted
SELECT T1.document_id, T1.template_id, T2.template_details FROM Documents AS T1 JOIN Templates AS T2 ON T1.template_id = T2.template_id WHERE T1.document_name = "Robbin CV"
```

**713** (world_1, extra): What language is predominantly spoken in Aruba?

```sql
-- gold
SELECT T2.Language FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T1.Name = "Aruba" ORDER BY Percentage DESC LIMIT 1
-- predicted
SELECT Language FROM countrylanguage WHERE CountryCode = "AW" AND IsOfficial = "T" AND Percentage = "100.0"
```

### no_such_column (50)

**95** (car_1, hard): Which model of the car has the minimum horsepower?

```sql
-- gold
SELECT T1.Model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId = T2.Id ORDER BY T2.horsepower ASC LIMIT 1;
-- predicted
SELECT model FROM model_list WHERE horsepower = (SELECT MIN (horsepower) FROM car_names)
```

`no such column: horsepower`

**166** (car_1, extra): For all of the 4 cylinder cars, which model has the most horsepower?

```sql
-- gold
SELECT T1.Model FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId = T2.Id WHERE T2.Cylinders = 4 ORDER BY T2.horsepower DESC LIMIT 1;
-- predicted
SELECT T1.Model FROM model_list AS T1 JOIN car_names AS T2 ON T1.Model = T2.Model WHERE Cylinders = 4 ORDER BY Horsepower DESC LIMIT 1
```

`no such column: Cylinders`

**669** (poker_player, medium): What is the average earnings of poker players with height higher than 200?

```sql
-- gold
SELECT avg(T2.Earnings) FROM people AS T1 JOIN poker_player AS T2 ON T1.People_ID = T2.People_ID WHERE T1.Height > 200
-- predicted
SELECT avg(Earnings) FROM poker_player WHERE Height > 200
```

`no such column: Height`

### wrong_structure (36)

**47** (pets_1, medium): Find the weight of the youngest dog.

```sql
-- gold
SELECT weight FROM pets ORDER BY pet_age LIMIT 1
-- predicted
SELECT weight FROM Pets WHERE pet_age = (SELECT max(pet_age) FROM Pets WHERE petType = "dog") AND petType = "dog"
```

**635** (tvshow, hard): which countries' tv channels are not playing any cartoon written by Todd Casey?

```sql
-- gold
SELECT country FROM TV_Channel EXCEPT SELECT T1.country FROM TV_Channel AS T1 JOIN cartoon AS T2 ON T1.id = T2.Channel WHERE T2.written_by = 'Todd Casey'
-- predicted
SELECT country FROM TV_channel WHERE id NOT IN (SELECT channel FROM cartoon WHERE written_by = "Todd Casey")
```

**785** (world_1, extra): What are the names of cities in Europe for which English is not the official language?

```sql
-- gold
SELECT DISTINCT T2.Name FROM country AS T1 JOIN city AS T2 ON T2.CountryCode = T1.Code WHERE T1.Continent = 'Europe' AND T1.Name NOT IN (SELECT T3.Name FROM country AS T3 JOIN countrylanguage AS T4 ON T3.Code = T4.CountryCode WHERE T4.IsOfficial = 'T' AND T4.Language = 'English')
-- predicted
SELECT Name FROM city WHERE CountryCode IN (SELECT Code FROM country WHERE Region = "Europe") EXCEPT SELECT T1.Name FROM country AS T2 JOIN city AS T1 ON T2.Capital = T1.ID JOIN countrylanguage AS T3 ON T2.Code = T3.CountryCode WHERE T3.Language = "English"
```

### wrong_filter (27)

**116** (car_1, hard): What is the count of the car models produced in the United States?

```sql
-- gold
SELECT count(*) FROM MODEL_LIST AS T1 JOIN CAR_MAKERS AS T2 ON T1.Maker = T2.Id JOIN COUNTRIES AS T3 ON T2.Country = T3.CountryId WHERE T3.CountryName = 'usa';
-- predicted
SELECT count(*) FROM model_list AS T1 JOIN car_makers AS T2 ON T1.Maker = T2.Id JOIN countries AS T3 ON T3.CountryId = T2.Country WHERE T3.Continent = "United States"
```

**734** (world_1, easy): How many type of governments are in Africa?

```sql
-- gold
SELECT count(DISTINCT GovernmentForm) FROM country WHERE Continent = "Africa"
-- predicted
SELECT count(DISTINCT GovernmentForm) FROM country WHERE Region = "Africa"
```

**885** (network_1, medium): What are the names of the high schoolers and how many friends does each have?

```sql
-- gold
SELECT T2.name , count(*) FROM Friend AS T1 JOIN Highschooler AS T2 ON T1.student_id = T2.id GROUP BY T1.student_id
-- predicted
SELECT T1.name, count(*) FROM Highschooler AS T1 JOIN Friend AS T2 ON T1.id = T2.student_id GROUP BY T1.name
```

### wrong_output (19)

**16** (concert_singer, medium): What is the maximum capacity and the average of all stadiums ?

```sql
-- gold
select max(capacity), average from stadium
-- predicted
SELECT max(capacity), avg(capacity) FROM stadium
```

**496** (battle_death, medium): What are the death and injury situations caused by the ship with tonnage 't'?

```sql
-- gold
SELECT T1.killed , T1.injured FROM death AS T1 JOIN ship AS t2 ON T1.caused_by_ship_id = T2.id WHERE T2.tonnage = 't'
-- predicted
SELECT note, killed, injured FROM death AS T1 JOIN ship AS T2 ON T1.caused_by_ship_id = T2.id WHERE T2.tonnage = 't'
```

**728** (world_1, easy): How many people live in Gelderland district?

```sql
-- gold
SELECT sum(Population) FROM city WHERE District = "Gelderland"
-- predicted
SELECT Population FROM city WHERE District = "Gelderland"
```

### value_case (16)

**83** (pets_1, hard): Find the last name of the student who has a cat that is age 3.

```sql
-- gold
SELECT T1.lname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pet_age = 3 AND T3.pettype = 'cat'
-- predicted
SELECT T1.LName FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.PetType = 'Cat' AND T3.pet_age = 3
```

**182** (flight_2, easy): Which abbreviation corresponds to Jetblue Airways?

```sql
-- gold
SELECT Abbreviation FROM AIRLINES WHERE Airline = "JetBlue Airways"
-- predicted
SELECT Abbreviation FROM airlines WHERE Airline = "Jetblue Airways"
```

**554** (student_transcripts_tracking, medium): What is the mobile phone number of the student named Timmothy Ward ?

```sql
-- gold
select cell_mobile_number from students where first_name = 'timmothy' and last_name = 'ward'
-- predicted
SELECT cell_mobile_number FROM Students WHERE first_name = "Timmothy" AND last_name = "Ward"
```

### distinct (13)

**57** (pets_1, extra): Find the first name of students who have cat or dog pet.

```sql
-- gold
SELECT DISTINCT T1.Fname FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pettype = 'cat' OR T3.pettype = 'dog'
-- predicted
SELECT T1.fname FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.pettype = 'cat' OR T3.pettype = 'dog'
```

**535** (student_transcripts_tracking, hard): Who is enrolled in a Bachelor degree program? List the first name, middle name, last name.

```sql
-- gold
SELECT DISTINCT T1.first_name , T1.middle_name , T1.last_name FROM Students AS T1 JOIN Student_Enrolment AS T2 ON T1.student_id = T2.student_id JOIN Degree_Programs AS T3 ON T2.degree_program_id = T3.degree_program_id WHERE T3.degree_summary_name = 'Bachelor'
-- predicted
SELECT T1.first_name, T1.middle_name, T1.last_name FROM Students AS T1 JOIN Student_Enrolment AS T2 ON T1.student_id = T2.student_id JOIN Degree_Programs AS T3 ON T2.degree_program_id = T3.degree_program_id WHERE T3.degree_summary_name = "Bachelor"
```

**781** (world_1, easy): Give the country codes for countries in which people speak langauges that are not English.

```sql
-- gold
SELECT DISTINCT CountryCode FROM countrylanguage WHERE LANGUAGE != "English"
-- predicted
SELECT CountryCode FROM countrylanguage WHERE Language != 'English'
```

### wrong_value (10)

**9** (concert_singer, easy): What are  the different countries with singers above age 20?

```sql
-- gold
SELECT DISTINCT country FROM singer WHERE age > 20
-- predicted
SELECT Country FROM singer WHERE Age > 20 GROUP BY Country HAVING COUNT(*) > 1
```

**485** (wta_1, medium): How many different winners both participated in the WTA Championships and were left handed?

```sql
-- gold
SELECT count(DISTINCT winner_name) FROM matches WHERE tourney_name = 'WTA Championships' AND winner_hand = 'L'
-- predicted
SELECT COUNT (DISTINCT winner_name) FROM matches WHERE winner_hand = 'left' AND tourney_name = 'WTA Championships'
```

**774** (world_1, extra): What are the African countries that have a  population less than any country in Asia?

```sql
-- gold
SELECT Name FROM country WHERE Continent = "Africa" AND population < (SELECT max(population) FROM country WHERE Continent = "Asia")
-- predicted
SELECT Name FROM country WHERE Population < (SELECT MIN (Population) FROM country WHERE Continent = 'Africa') AND Continent = 'Asia'
```

### wrong_grouping (7)

**33** (concert_singer, medium): Show the name and theme for all concerts and the number of singers in each concert.

```sql
-- gold
SELECT T2.concert_name , T2.theme , count(*) FROM singer_in_concert AS T1 JOIN concert AS T2 ON T1.concert_id = T2.concert_id GROUP BY T2.concert_id
-- predicted
SELECT T1.concert_name, T1.theme, count(*) FROM concert AS T1 JOIN singer_in_concert AS T2 ON T1.concert_id = T2.concert_id GROUP BY T1.concert_name
```

**231** (flight_2, extra): Find the abbreviation and country of the airline that has fewest number of flights?

```sql
-- gold
SELECT T1.Abbreviation , T1.Country FROM AIRLINES AS T1 JOIN FLIGHTS AS T2 ON T1.uid = T2.Airline GROUP BY T1.Airline ORDER BY count(*) LIMIT 1
-- predicted
SELECT T1.Abbreviation, T1.Country FROM airlines AS T1 JOIN flights AS T2 ON T1.uid = T2.Airline GROUP BY T1.uid ORDER BY count(*) LIMIT 1
```

**471** (wta_1, medium): Find the total ranking points for each player and their first name.

```sql
-- gold
SELECT sum(ranking_points) , T1.first_name FROM players AS T1 JOIN rankings AS T2 ON T1.player_id = T2.player_id GROUP BY T1.first_name
-- predicted
SELECT T1.first_name, sum(T2.ranking_points) FROM players AS T1 JOIN rankings AS T2 ON T1.player_id = T2.player_id GROUP BY T1.player_id
```

### wrong_order_limit (5)

**6** (concert_singer, medium): Show the name and the release year of the song by the youngest singer.

```sql
-- gold
SELECT song_name , song_release_year FROM singer ORDER BY age LIMIT 1
-- predicted
SELECT Song_Name, Song_release_year FROM singer ORDER BY Age DESC LIMIT 1
```

**453** (wta_1, medium): Find the first name and country code of the oldest player.

```sql
-- gold
SELECT first_name , country_code FROM players ORDER BY birth_date LIMIT 1
-- predicted
SELECT first_name, country_code FROM players ORDER BY birth_date DESC LIMIT 1
```

**454** (wta_1, medium): What is the first name and country code of the oldest player?

```sql
-- gold
SELECT first_name , country_code FROM players ORDER BY birth_date LIMIT 1
-- predicted
SELECT first_name, country_code FROM players ORDER BY birth_date DESC LIMIT 1
```

### no_such_table (4)

**131** (car_1, extra): What is the maximum horsepower and the make of the car models with 3 cylinders?

```sql
-- gold
SELECT T2.horsepower , T1.Make FROM CAR_NAMES AS T1 JOIN CARS_DATA AS T2 ON T1.MakeId = T2.Id WHERE T2.cylinders = 3 ORDER BY T2.horsepower DESC LIMIT 1;
-- predicted
SELECT T1.Maker, T1.Model FROM car_list AS T1 JOIN cars_data AS T2 ON T1.Id = T2.Id WHERE T2.Cylinders = 3 GROUP BY T1.Model ORDER BY T2.Horsepower DESC LIMIT 1
```

`no such table: car_list`

**445** (wta_1, easy): Find the name of tourney that has more than 10 matches.

```sql
-- gold
SELECT tourney_name FROM matches GROUP BY tourney_name HAVING count(*) > 10
-- predicted
SELECT T1.tourney_name FROM matches AS T1 JOIN tournaments AS T2 ON T1.tourney_id = T2.tourney_id GROUP BY T1.tourney_id HAVING count(*) > 10
```

`no such table: tournaments`

**446** (wta_1, easy): What are the names of tournaments that have more than 10 matches?

```sql
-- gold
SELECT tourney_name FROM matches GROUP BY tourney_name HAVING count(*) > 10
-- predicted
SELECT DISTINCT T1.tourney_name FROM matches AS T1 JOIN tournaments AS T2 ON T1.tourney_id = T2.tourney_id GROUP BY T1.tourney_id HAVING COUNT(*) > 10
```

`no such table: tournaments`

### ambiguous_column (3)

**103** (car_1, hard): Which distinct car models are the produced after 1980?

```sql
-- gold
SELECT DISTINCT T1.model FROM MODEL_LIST AS T1 JOIN CAR_NAMES AS T2 ON T1.model = T2.model JOIN CARS_DATA AS T3 ON T2.MakeId = T3.id WHERE T3.year > 1980;
-- predicted
SELECT DISTINCT Model FROM car_names AS T1 JOIN model_list AS T2 ON T1.Model = T2.Model WHERE T1.Year > 1980
```

`ambiguous column name: Model`

**122** (car_1, medium): What are the makers and models?

```sql
-- gold
SELECT Maker , Model FROM MODEL_LIST;
-- predicted
SELECT T1.Maker, T2.Model FROM car_makers AS T1 JOIN model_list AS T2 ON T1.Id = Maker
```

`ambiguous column name: Maker`

**369** (cre_Doc_Template_Mgt, medium): Show all document ids, names and the number of paragraphs in each document.

```sql
-- gold
SELECT T1.document_id , T2.document_name , count(*) FROM Paragraphs AS T1 JOIN Documents AS T2 ON T1.document_id = T2.document_id GROUP BY T1.document_id
-- predicted
SELECT document_id, document_name, count(*) FROM Documents AS T1 JOIN Paragraphs AS T2 ON T1.document_id = T2.document_id GROUP BY document_id
```

`ambiguous column name: document_id`

### syntax_error (1)

**501** (battle_death, medium): What are the distinct battle names which are between bulgarian commander 'Kaloyan' and latin commander 'Baldwin I'?

```sql
-- gold
SELECT name FROM battle WHERE bulgarian_commander = 'Kaloyan' AND latin_commander = 'Baldwin I'
-- predicted
SELECT DISTINCT name FROM battle WHERE bulgarian_commander BETWEEN 'Kaloyan' AND latin_commander BETWEEN 'Baldwin I'
```

`incomplete input`

### other_error (1)

**529** (student_transcripts_tracking, extra): What is the semester which most student registered in? Show both the name and the id.

```sql
-- gold
SELECT T1.semester_name , T1.semester_id FROM Semesters AS T1 JOIN Student_Enrolment AS T2 ON T1.semester_id = T2.semester_id GROUP BY T1.semester_id ORDER BY count(*) DESC LIMIT 1
-- predicted
SELECT semester_name, semester_id FROM semesters ORDER BY count(*) DESC LIMIT 1
```

`misuse of aggregate: count()`
