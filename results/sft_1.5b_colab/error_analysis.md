# Error analysis: sft_1.5b_colab

275 of 1,034 questions wrong. Types are explained in `src/text2sql/error_analysis.py`.

| Type | Total | Easy | Medium | Hard | Extra |
|---|---|---|---|---|---|
| no_such_column | 75 | 0 | 25 | 29 | 21 |
| wrong_tables | 51 | 8 | 23 | 11 | 9 |
| wrong_structure | 33 | 1 | 2 | 16 | 14 |
| wrong_filter | 30 | 2 | 10 | 9 | 9 |
| wrong_output | 22 | 4 | 11 | 0 | 7 |
| value_case | 22 | 5 | 10 | 5 | 2 |
| distinct | 12 | 6 | 3 | 1 | 2 |
| wrong_value | 7 | 2 | 3 | 1 | 1 |
| wrong_grouping | 7 | 1 | 4 | 1 | 1 |
| no_such_table | 6 | 2 | 2 | 0 | 2 |
| wrong_order_limit | 5 | 1 | 4 | 0 | 0 |
| ambiguous_column | 2 | 0 | 2 | 0 | 0 |
| other_error | 2 | 0 | 0 | 0 | 2 |
| other | 1 | 0 | 0 | 1 | 0 |

## Databases with the most errors

| Database | Wrong | Questions | Accuracy |
|---|---|---|---|
| world_1 | 61 | 120 | 49.2% |
| car_1 | 49 | 92 | 46.7% |
| student_transcripts_tracking | 27 | 78 | 65.4% |
| dog_kennels | 27 | 82 | 67.1% |
| wta_1 | 26 | 62 | 58.1% |
| pets_1 | 12 | 42 | 71.4% |
| network_1 | 12 | 56 | 78.6% |
| course_teach | 10 | 30 | 66.7% |

## Examples

### no_such_column (75)

**12** (concert_singer, hard): List all song names by singers above the average age.

```sql
-- gold
SELECT song_name FROM singer WHERE age > (SELECT avg(age) FROM singer)
-- predicted
SELECT T2.song_name FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.singer_id = T2.singer_id WHERE T1.age > (SELECT avg(age) FROM singer)
```

`no such column: T2.song_name`

**152** (car_1, extra): What are the different models created by either the car maker General Motors or weighed more than 3500?

```sql
-- gold
SELECT DISTINCT T2.Model FROM CAR_NAMES AS T1 JOIN MODEL_LIST AS T2 ON T1.Model = T2.Model JOIN CAR_MAKERS AS T3 ON T2.Maker = T3.Id JOIN CARS_DATA AS T4 ON T1.MakeId = T4.Id WHERE T3.FullName = 'General Motors' OR T4.weight > 3500;
-- predicted
SELECT DISTINCT T1.Model FROM model_list AS T1 JOIN car_makers AS T2 ON T1.Maker = T2.Id JOIN cars_data AS T3 ON T3.MakeId = T2.Id WHERE T2.Maker = "General Motors" OR T3.Weight > 3500
```

`no such column: T3.MakeId`

**500** (battle_death, extra): What is the ship id and name that caused most total injuries?

```sql
-- gold
SELECT T2.id , T2.name FROM death AS T1 JOIN ship AS t2 ON T1.caused_by_ship_id = T2.id GROUP BY T2.id ORDER BY count(*) DESC LIMIT 1
-- predicted
SELECT caused_by_ship_id, name FROM death GROUP BY caused_by_ship_id ORDER BY sum(injured) DESC LIMIT 1
```

`no such column: name`

### wrong_tables (51)

**40** (concert_singer, medium): What is the name and country of origin of every singer who has a song with the word 'Hey' in its title?

```sql
-- gold
SELECT name , country FROM singer WHERE song_name LIKE '%Hey%'
-- predicted
SELECT T1.Name, T1.Country FROM singer AS T1 JOIN singer_in_concert AS T2 ON T1.Singer_ID = T2.Singer_ID JOIN concert AS T3 ON T2.concert_ID = T3.concert_ID WHERE T3.concert_name LIKE '%Hey%'
```

**353** (cre_Doc_Template_Mgt, medium): What are the distinct template type descriptions for the templates ever used by any document?

```sql
-- gold
SELECT DISTINCT T1.template_type_description FROM Ref_template_types AS T1 JOIN Templates AS T2 ON T1.template_type_code = T2.template_type_code JOIN Documents AS T3 ON T2.Template_ID = T3.template_ID
-- predicted
SELECT DISTINCT T1.template_type_description FROM Ref_Template_Types AS T1 JOIN Templates AS T2 ON T1.template_type_code = T2.template_type_code
```

**708** (world_1, easy): Which continent is Anguilla in?

```sql
-- gold
SELECT Continent FROM country WHERE Name = "Anguilla"
-- predicted
SELECT T1.Continent FROM country AS T1 JOIN city AS T2 ON T1.Code = T2.CountryCode WHERE T2.Name = "Anguilla"
```

### wrong_structure (33)

**61** (pets_1, extra): Find the major and age of students who do not have a cat pet.

```sql
-- gold
SELECT major , age FROM student WHERE stuid NOT IN (SELECT T1.stuid FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T3.petid = T2.petid WHERE T3.pettype = 'cat')
-- predicted
SELECT major, age FROM Student EXCEPT SELECT T1.major, T1.age FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T3.pettype = 'cat'
```

**636** (tvshow, hard): What are the countries that are not playing cartoons written by Todd Casey?

```sql
-- gold
SELECT country FROM TV_Channel EXCEPT SELECT T1.country FROM TV_Channel AS T1 JOIN cartoon AS T2 ON T1.id = T2.Channel WHERE T2.written_by = 'Todd Casey'
-- predicted
SELECT Country FROM TV_Channel WHERE id NOT IN (SELECT channel FROM Cartoon WHERE Written_by = "Todd Casey")
```

**818** (world_1, extra): What is the total number of countries where Spanish is spoken by the largest percentage of people?

```sql
-- gold
SELECT count(*) , max(Percentage) FROM countrylanguage WHERE LANGUAGE = "Spanish" GROUP BY CountryCode
-- predicted
SELECT COUNT(*) FROM countrylanguage WHERE Language = "Spanish" AND Percentage = (SELECT MAX(Percentage) FROM countrylanguage WHERE Language = "Spanish")
```

### wrong_filter (30)

**148** (car_1, medium): What is the number of car models created by the car maker American Motor Company?

```sql
-- gold
SELECT count(*) FROM CAR_MAKERS AS T1 JOIN MODEL_LIST AS T2 ON T1.Id = T2.Maker WHERE T1.FullName = 'American Motor Company';
-- predicted
SELECT count(*) FROM car_makers AS T1 JOIN model_list AS T2 ON T1.id = T2.maker WHERE T1.maker = "American Motor Company"
```

**748** (world_1, extra): What are the names of nations where both English and French are official languages?

```sql
-- gold
SELECT T1.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "English" AND T2.IsOfficial = "T" INTERSECT SELECT T1.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = "French" AND T2.IsOfficial = "T"
-- predicted
SELECT T1.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = 'English' INTERSECT SELECT T1.Name FROM country AS T1 JOIN countrylanguage AS T2 ON T1.Code = T2.CountryCode WHERE T2.Language = 'French'
```

**798** (world_1, medium): Find the average life expectancy and total population for each continent where the average life expectancy is shorter than 72?

```sql
-- gold
SELECT sum(Population) , avg(LifeExpectancy) , Continent FROM country GROUP BY Continent HAVING avg(LifeExpectancy) < 72
-- predicted
SELECT avg(LifeExpectancy), sum(Population), Continent FROM country WHERE LifeExpectancy < 72 GROUP BY Continent
```

### wrong_output (22)

**16** (concert_singer, medium): What is the maximum capacity and the average of all stadiums ?

```sql
-- gold
select max(capacity), average from stadium
-- predicted
SELECT max(capacity), avg(capacity) FROM stadium
```

**493** (battle_death, medium): List the name, date and result of each battle.

```sql
-- gold
SELECT name , date FROM battle
-- predicted
SELECT name, date, result FROM battle
```

**581** (student_transcripts_tracking, easy): Describe the section h.

```sql
-- gold
SELECT section_description FROM Sections WHERE section_name = 'h'
-- predicted
SELECT section_name FROM sections WHERE section_name = "h"
```

### value_case (22)

**53** (pets_1, hard): Find the number of dog pets that are raised by female students (with sex F).

```sql
-- gold
SELECT count(*) FROM student AS T1 JOIN has_pet AS T2 ON T1.stuid = T2.stuid JOIN pets AS T3 ON T2.petid = T3.petid WHERE T1.sex = 'F' AND T3.pettype = 'dog'
-- predicted
SELECT count(*) FROM Student AS T1 JOIN Has_Pet AS T2 ON T1.StuID = T2.StuID JOIN Pets AS T3 ON T2.PetID = T3.PetID WHERE T1.sex = 'F' AND T3.pettype = 'Dog'
```

**214** (flight_2, medium): Give the number of Jetblue Airways flights.

```sql
-- gold
SELECT count(*) FROM FLIGHTS AS T1 JOIN AIRLINES AS T2 ON T1.Airline = T2.uid WHERE T2.Airline = "JetBlue Airways"
-- predicted
SELECT count(*) FROM flights AS T1 JOIN airlines AS T2 ON T1.Airline = T2.uid WHERE T2.Airline = "Jetblue Airways"
```

**724** (world_1, medium): What is the average life expectancy in African countries that are republics?

```sql
-- gold
SELECT avg(LifeExpectancy) FROM country WHERE Continent = "Africa" AND GovernmentForm = "Republic"
-- predicted
SELECT avg(T1.lifeexpectancy) FROM country AS T1 JOIN country AS T2 ON T1.code = T2.capital WHERE T2.continent = 'Africa' AND T2.governmentform = 'republic'
```

### distinct (12)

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

### wrong_value (7)

**9** (concert_singer, easy): What are  the different countries with singers above age 20?

```sql
-- gold
SELECT DISTINCT country FROM singer WHERE age > 20
-- predicted
SELECT country FROM singer WHERE age > 20 GROUP BY country HAVING count(*) > 1
```

**458** (wta_1, medium): What are the full names of all left handed players, in order of birth date?

```sql
-- gold
SELECT first_name , last_name FROM players WHERE hand = 'L' ORDER BY birth_date
-- predicted
SELECT first_name, last_name FROM players WHERE hand = 'left' ORDER BY birth_date
```

**610** (tvshow, medium): What is the series name of the TV Channel that shows the cartoon "The Rise of the Blue Beetle"?

```sql
-- gold
SELECT T1.series_name FROM TV_Channel AS T1 JOIN Cartoon AS T2 ON T1.id = T2.Channel WHERE T2.Title = "The Rise of the Blue Beetle!";
-- predicted
SELECT T1.series_name FROM TV_Channel AS T1 JOIN Cartoon AS T2 ON T1.id = T2.channel WHERE T2.Title = "The Rise of the Blue Beetle"
```

### wrong_grouping (7)

**459** (wta_1, hard): Find the first name and country code of the player who did the most number of tours.

```sql
-- gold
SELECT T1.country_code , T1.first_name FROM players AS T1 JOIN rankings AS T2 ON T1.player_id = T2.player_id ORDER BY T2.tours DESC LIMIT 1
-- predicted
SELECT T1.first_name, T1.country_code FROM players AS T1 JOIN rankings AS T2 ON T1.player_id = T2.player_id GROUP BY T1.player_id ORDER BY count(*) DESC LIMIT 1
```

**642** (tvshow, easy): What are the ids of all tv channels that have more than 2 TV channels?

```sql
-- gold
SELECT id FROM tv_channel GROUP BY country HAVING count(*) > 2
-- predicted
SELECT id FROM TV_Channel GROUP BY id HAVING count(*) > 2
```

**860** (orchestra, medium): Show the years in which orchestras that have given more than one performance are founded.

```sql
-- gold
SELECT Year_of_Founded FROM orchestra AS T1 JOIN performance AS T2 ON T1.Orchestra_ID = T2.Orchestra_ID GROUP BY T2.Orchestra_ID HAVING COUNT(*) > 1
-- predicted
SELECT T1.Year_of_Founded FROM orchestra AS T1 JOIN performance AS T2 ON T1.Orchestra_ID = T2.Orchestra_ID GROUP BY T1.Year_of_Founded HAVING COUNT(*) > 1
```

### no_such_table (6)

**445** (wta_1, easy): Find the name of tourney that has more than 10 matches.

```sql
-- gold
SELECT tourney_name FROM matches GROUP BY tourney_name HAVING count(*) > 10
-- predicted
SELECT T1.tourney_name FROM matches AS T1 JOIN tournaments AS T2 ON T1.tourney_id = T2.tourney_id GROUP BY T1.tourney_name HAVING count(*) > 10
```

`no such table: tournaments`

**938** (dog_kennels, extra): What is the description of the treatment type that costs the least money in total?

```sql
-- gold
SELECT T1.treatment_type_description FROM Treatment_types AS T1 JOIN Treatments AS T2 ON T1.treatment_type_code = T2.treatment_type_code GROUP BY T1.treatment_type_code ORDER BY sum(cost_of_treatment) ASC LIMIT 1
-- predicted
SELECT T1.treatment_type_description FROM T1 JOIN T2 ON T1.treatment_type_code = T2.treatment_type_code GROUP BY T1.treatment_type_code ORDER BY sum(T2.cost_of_treatment) LIMIT 1
```

`no such table: T1`

**948** (dog_kennels, medium): List the cost of each treatment and the corresponding treatment type description.

```sql
-- gold
SELECT T1.cost_of_treatment , T2.treatment_type_description FROM Treatments AS T1 JOIN treatment_types AS T2 ON T1.treatment_type_code = T2.treatment_type_code
-- predicted
SELECT T2.cost_of_treatment, T1.treatment_type_description FROM T1 JOIN T2 ON T1.treatment_type_code = T2.treatment_type_code
```

`no such table: T1`

### wrong_order_limit (5)

**392** (course_teach, medium): Where is the youngest teacher from?

```sql
-- gold
SELECT Hometown FROM teacher ORDER BY Age ASC LIMIT 1
-- predicted
SELECT Hometown FROM teacher ORDER BY Age DESC LIMIT 1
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

### ambiguous_column (2)

**90** (car_1, medium): For each continent, list its id, name, and how many countries it has?

```sql
-- gold
SELECT T1.ContId , T1.Continent , count(*) FROM CONTINENTS AS T1 JOIN COUNTRIES AS T2 ON T1.ContId = T2.Continent GROUP BY T1.ContId;
-- predicted
SELECT ContId, Continent, COUNT(*) FROM continents AS T1 JOIN countries AS T2 ON T1.ContId = T2.Continent GROUP BY T1.ContId
```

`ambiguous column name: Continent`

**369** (cre_Doc_Template_Mgt, medium): Show all document ids, names and the number of paragraphs in each document.

```sql
-- gold
SELECT T1.document_id , T2.document_name , count(*) FROM Paragraphs AS T1 JOIN Documents AS T2 ON T1.document_id = T2.document_id GROUP BY T1.document_id
-- predicted
SELECT document_id, document_name, count(*) FROM Documents AS T1 JOIN Paragraphs AS T2 ON T1.document_id = T2.document_id GROUP BY T1.document_id
```

`ambiguous column name: document_id`

### other_error (2)

**177** (car_1, extra): What are the id and names of the countries which have more than 3 car makers or produce the 'fiat' model?

```sql
-- gold
SELECT T1.countryId , T1.CountryName FROM Countries AS T1 JOIN CAR_MAKERS AS T2 ON T1.CountryId = T2.Country GROUP BY T1.countryId HAVING count(*) > 3 UNION SELECT T1.countryId , T1.CountryName FROM Countries AS T1 JOIN CAR_MAKERS AS T2 ON T1.CountryId = T2.Country JOIN MODEL_LIST AS T3 ON T2.Id = T3.Maker WHERE T3.Model = 'fiat';
-- predicted
SELECT T1.CountryId, T1.CountryName FROM countries AS T1 JOIN car_makers AS T2 ON T1.CountryId = T2.Country WHERE T2.Country = 'Fiat' OR COUNT(*) > 3
```

`misuse of aggregate function COUNT()`

**178** (car_1, extra): What are the ids and names of all countries that either have more than 3 car makers or produce fiat model ?

```sql
-- gold
select t1.countryid , t1.countryname from countries as t1 join car_makers as t2 on t1.countryid = t2.country group by t1.countryid having count(*) > 3 union select t1.countryid , t1.countryname from countries as t1 join car_makers as t2 on t1.countryid = t2.country join model_list as t3 on t2.id = t3.maker where t3.model = 'fiat';
-- predicted
SELECT T1.CountryId, T1.CountryName FROM countries AS T1 JOIN car_makers AS T2 ON T1.CountryId = T2.Country WHERE T2.Country = "Fiat" OR COUNT(*) > 3
```

`misuse of aggregate function COUNT()`

### other (1)

**899** (network_1, hard): What are the ids of students who both have friends and are liked?

```sql
-- gold
SELECT student_id FROM Friend INTERSECT SELECT liked_id FROM Likes
-- predicted
SELECT student_id FROM Likes INTERSECT SELECT student_id FROM Friend
```
