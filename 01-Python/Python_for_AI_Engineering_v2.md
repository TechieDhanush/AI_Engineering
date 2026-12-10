# Python for AI Engineering — Version 2.0

Study notes • Fundamentals to LLM applications • Interview preparation

Based on the Codebasics [Python Tutorial for AI](https://www.youtube.com/watch?v=6GuyMZ-cSzE), expanded with intermediate Python, numerical computing and practical engineering patterns. Examples use modern Python (3.10+) and Pydantic v2. External API examples require credentials, compatible SDKs and a supported model ID; outputs are illustrative unless deterministic.

Scope: Core Python, applied AI development and six advanced skill buckets. Dedicated DSA and algorithm interview preparation are intentionally excluded. Existing basic collection operations and Python complexity observations remain. Examples are teaching snippets; some require prior definitions, local files, installed packages or credentials. They have not all been executed end-to-end.

## 1. Python fundamentals and data types

Python is a high-level, general-purpose, dynamically and strongly typed language supporting procedural, functional and object-oriented programming. Its readable syntax and ecosystem make it particularly useful for AI. NumPy supports numerical computation; Pandas handles tabular data; scikit-learn provides ML algorithms; PyTorch and TensorFlow support deep learning; Transformers provides pretrained models; LangChain and LangGraph support LLM workflows; FastAPI, Pydantic and Streamlit support applications.

A variable is a name referencing an object. Types belong to objects, not names. Reassignment can change the type of object referenced; incompatible types generally require explicit conversion.

```python
x = 100
print(type(x))  # <class 'int'>
x = 'Artificial Intelligence'
print(type(x))  # <class 'str'>
print(int('100') + 50)  # 150
# '100' + 20 raises TypeError
```

| Type | Meaning | Example |
|---|---|---|
| int | Whole number | 100 |
| float | Floating-point number | 99.5 |
| str | Text | 'Python' |
| bool | Boolean | True |
| list | Ordered mutable collection | [1, 2] |
| tuple | Ordered immutable collection | (1, 2) |
| dict | Key-value mapping | {'score': 5} |
| set | Unique hashable elements | {1, 2} |
| NoneType | Absence of value | None |
| bytes | Immutable binary data | b'hello' |

Built-ins: `type()` returns the type; `id()` returns object identity; `len()` counts elements; `isinstance()` checks type; `int()`, `float()`, `str()` and `bool()` convert values; `print()` displays output.

### Mutability and object references

Lists, dictionaries and sets are mutable. Strings, integers, floats, booleans and tuples are immutable. A tuple can nevertheless contain mutable objects. Assignment does not copy an object.

```python
a = [10, 20]
b = a
b.append(30)
print(a)  # [10, 20, 30]
c = a.copy()  # separate outer list
```

`a` and `b` point to the same list. `==` compares values; `is` compares identity. Use `is None` to check for absence of value. This matters when sharing agent state and conversation histories.

PEP 8: use `snake_case` for variables/functions, `PascalCase` for classes, `UPPER_CASE` for constants and a leading underscore for internal-use names.

## 2. Operators and strings

| Operator | Meaning | Example for a=10, b=3 |
|---|---|---|
| + | Addition | 13 |
| - | Subtraction | 7 |
| * | Multiplication | 30 |
| / | Division | 3.333... |
| // | Floor division | 3 |
| % | Remainder | 1 |
| ** | Exponentiation | 1000 |

Comparison operators: `==`, `!=`, `>`, `<`, `>=`, `<=`. Logical operators: `and`, `or`, `not`. Membership: `in`. Identity: `is`.

```python
revenue, expenses = 50000, 30000
profit = revenue - expenses
margin = profit / revenue * 100
print(f'Profit: {profit}')  # 20000
print(f'Margin: {margin:.2f}%')  # 40.00%
confidence = 0.95
if confidence >= 0.90 and profit > 0:
    print('Condition satisfied')
```

Strings are immutable sequences. Indexing starts at zero; negative indices count from the end; slices exclude the stop index.

```python
text = 'Artificial Intelligence'
print(text[0], text[-1], text[:10])  # A e Artificial
review = '  This PRODUCT is AMAZING!  '
print(review.strip().lower())
words = 'AI ML NLP'.split()
print(', '.join(words))  # AI, ML, NLP
```

Other methods: `upper`, `replace`, `find`, `startswith`, `endswith`. Lowercasing can help traditional NLP but can lose meaningful information for LLMs. Single, double and triple quotes delimit strings; triple quotes support multiline text.

```python
topic, difficulty = 'Machine Learning', 'Beginner'
prompt = f'Explain {topic} for a {difficulty} learner.'
```

F-strings are widely used in prompts, logging and API development.

## 3. Lists, tuples, sets and dictionaries

### Lists

Ordered, mutable, duplicate-friendly collections. Useful for messages, embeddings, predictions and documents.

```python
models = ['GPT', 'Gemini', 'Claude', 'Llama']
print(models[0], models[-1])  # GPT Llama
print(models[1:3])  # ['Gemini', 'Claude']
print(models[:2])  # ['GPT', 'Gemini']
print(models[::-1])  # reversed copy
models.append('Other')
```

Methods: `append` adds one element, `extend` adds an iterable's elements, `insert` adds at an index, `remove` removes first match, `pop` removes and returns, `sort` sorts in place, `reverse` reverses in place, `count` counts matches, `index` locates first match, `clear` empties the list.

### Tuples

Ordered and immutable. Useful for fixed dimensions, RGB values and multiple return values.

```python
width, height = (1920, 1080)
purple = (128, 0, 128)
red, green, blue = purple  # unpacking
```

### Dictionaries

Key-value mappings with unique hashable keys and insertion order. Access missing keys with `get` when a default is appropriate; bracket access raises KeyError.

```python
model = {'name': 'Gemini', 'temperature': 0.7}
print(model['name'])
print(model.get('max_tokens', 1000))
financials = {
    'Q1': {'revenue': 50000, 'expenses': 20000},
    'Q2': {'revenue': 60000, 'expenses': 30000}
}
for quarter, data in financials.items():
    data['profit'] = data['revenue'] - data['expenses']
    print(quarter, data['profit'])  # 30000 each
messages = [
    {'role': 'user', 'content': 'What is AI?'},
    {'role': 'assistant', 'content': 'Artificial intelligence.'}
]
```

Methods: `keys`, `values`, `items`, `update`, `pop`, `setdefault`, `get`.

### Sets

Unordered collections of unique hashable elements; useful for deduplication and membership.

```python
a = {'Python', 'ML', 'NLP'}
b = {'Python', 'FastAPI', 'RAG'}
print(a & b)  # intersection: {'Python'}
print(a | b)  # union
print(a - b)  # difference
print(a ^ b)  # symmetric difference
keywords = ['AI', 'ML', 'AI', 'NLP']
unique = list(dict.fromkeys(keywords))  # preserves order
```

| Property | List | Tuple | Set | Dict |
|---|---|---|---|---|
| Ordered | Yes | Yes | No | Insertion order |
| Mutable | Yes | No | Yes | Yes |
| Duplicates | Yes | Yes | No | Values only |
| Access | Index | Index | Membership | Key |
| Membership average | O(n) | O(n) | O(1) | O(1) keys |

## 4. Control flow and comprehensions

```python
score = 85
if score >= 80:
    print('Positive')
elif score >= 50:
    print('Neutral')
else:
    print('Negative')

for i in range(1, 5):
    print(i)  # 1, 2, 3, 4
for index, model in enumerate(['GPT', 'Gemini'], start=1):
    print(index, model)
for revenue, expense in zip([50, 60], [20, 30]):
    print(revenue - expense)  # 30 each
attempt = 1
while attempt <= 3:
    print(attempt)
    attempt += 1
```

Indentation defines blocks. `break` exits a loop; `continue` skips the current iteration; `pass` is a no-op placeholder. `range` excludes its stop value. `zip` stops at the shortest iterable by default.

```python
reviews = ['Great product', '', 'Bad quality']
for review in reviews:
    if not review.strip():
        continue
    print(review)
squares = [i ** 2 for i in range(5)]  # [0, 1, 4, 9, 16]
valid = [r for r in reviews if r.strip()]
lookup = {i: i ** 2 for i in range(1, 4)}
```

AI applications: filter invalid inputs, route tasks to different models, batch requests and control agent iterations.

## 5. Functions and modular programming

Functions are reusable blocks of logic. Parameters are names in a definition; arguments are supplied values. `return` produces a value; `print` displays information and returns None.

```python
def calculate_financials(revenue, expenses):
    profit = revenue - expenses
    return profit, profit / revenue * 100

profit, margin = calculate_financials(50000, 30000)
print(profit, margin)  # 20000 40.0

def generate_prompt(topic, difficulty='beginner'):
    return f'Explain {topic} for a {difficulty} learner.'

print(generate_prompt('RAG'))
print(generate_prompt(topic='RAG', difficulty='advanced'))
```

Multiple return values are packed into a tuple. Default arguments make functions configurable. Positional arguments follow parameter order; keyword arguments identify parameters by name.

### Variable arguments and unpacking

```python
def total(*args):
    return sum(args)  # args is a tuple

def configure(**kwargs):
    for key, value in kwargs.items():
        print(key, value)  # kwargs is a dict

print(total(10, 20, 30))  # 60
configure(model='Gemini', temperature=0.7)

def add(a, b):
    return a + b
print(add(*[10, 20]))  # 30
print(add(**{'a': 10, 'b': 20}))  # 30
```

### Scope and mutable defaults

LEGB: Local -> Enclosing -> Global -> Built-in. Python searches in this order.

```python
x = 100
def outer():
    x = 50
    def inner():
        x = 10
        print(x)
    inner()
outer()  # 10

# Avoid def add_message(message, history=[]):
def add_message(message, history=None):
    if history is None:
        history = []
    history.append(message)
    return history
```

Mutable defaults are evaluated once at function definition and can leak state across calls or users. Use None and initialize inside the function. Docstrings document function behavior.

## 6. Object-oriented programming

A class is a blueprint; an object is an instance. Attributes hold data; methods define behavior. `self` refers to the current instance; `__init__` initializes it (`__new__` creates it).

```python
class Employee:
    def __init__(self, name, salary):
        self.name = name
        self.salary = salary
    def calculate_bonus(self):
        return self.salary * 0.10

employee = Employee('Mohan', 80000)
print(employee.calculate_bonus())  # 8000.0
```

Four pillars: encapsulation (bundle data and behavior), inheritance (reuse parent functionality), polymorphism (common interface, different implementations), abstraction (hide implementation details).

```python
from abc import ABC, abstractmethod

class LLMProvider(ABC):
    def __init__(self, name):
        self._name = name  # internal-use convention
    @abstractmethod
    def generate(self, prompt):
        pass

class GeminiProvider(LLMProvider):
    def generate(self, prompt):
        return f'Gemini: {prompt}'

class GPTProvider(LLMProvider):
    def generate(self, prompt):
        return f'GPT: {prompt}'

for model in [GeminiProvider('Gemini'), GPTProvider('GPT')]:
    print(model.generate('Hello'))
```

These providers are illustrative stubs, not real API integrations. A single leading underscore does not enforce privacy.

```python
class AIModel:
    model_count = 0
    def __init__(self, name):
        self.name = name
        AIModel.model_count += 1
    def describe(self):
        return self.name
    @classmethod
    def total_models(cls):
        return cls.model_count
    @staticmethod
    def validate_temperature(value):
        return 0 <= value <= 1
```

Instance methods receive `self`; class methods receive `cls`; static methods receive neither automatically. Temperature bounds are provider-specific; the example illustrates a chosen local policy.

## 7. Advanced Python concepts

### Lambda, map, filter, reduce

```python
from functools import reduce
predictions = [{'label': 'cat', 'score': .75},
               {'label': 'dog', 'score': .95}]
ranked = sorted(predictions, key=lambda x: x['score'], reverse=True)
print(ranked[0])  # dog, .95
print(list(map(lambda x: x*2, [1, 2, 3])))  # [2, 4, 6]
print(list(filter(lambda x: x >= .8, [.3, .9, .95])))
print(reduce(lambda a, b: a+b, [1, 2, 3]))  # 6
```

Lambda is an anonymous single-expression function. Map transforms elements, filter selects elements and reduce combines elements. Prefer built-ins such as sum or comprehensions when clearer.

### Iterators and generators

An iterable can supply an iterator. An iterator maintains state and supplies the next value using `next`; exhaustion raises StopIteration. Generators suspend at `yield`, producing values lazily.

```python
iterator = iter([10, 20, 30])
print(next(iterator))  # 10

def generate_numbers():
    for i in range(5):
        yield i
for number in generate_numbers():
    print(number)

squares = (x*x for x in range(1000000))

def read_documents(path):
    with open(path, encoding='utf-8') as file:
        for line in file:
            yield line.strip()
```

Lists store all elements eagerly; generators produce them on demand. Useful for large datasets, batching and streamed responses.

### Decorators

```python
from functools import wraps

def logger(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print('Function started')
        result = func(*args, **kwargs)
        print('Function completed')
        return result
    return wrapper

@logger
def predict():
    return 'positive'
print(predict())
```

Decorators wrap or transform functions. Applications: timing, logging, retries, caching, authentication and FastAPI routes.

### Shallow and deep copy

```python
import copy
original = [[1, 2], [3, 4]]
shallow = copy.copy(original)
deep = copy.deepcopy(original)
original[0][0] = 100
print(shallow)  # [[100, 2], [3, 4]]
print(deep)  # [[1, 2], [3, 4]]
```

Shallow copies share nested references; deep copies recursively copy nested objects. Important for nested agent state.

### Async programming, threading and GIL

```python
import asyncio
async def call_model(name):
    await asyncio.sleep(2)  # simulates network I/O
    return f'{name} response'
async def main():
    results = await asyncio.gather(
        call_model('A'), call_model('B'), call_model('C'))
    print(results)
asyncio.run(main())
```

Three independent two-second waits take about two seconds concurrently versus six sequentially, ignoring overhead. `async def` defines a coroutine function; `await` suspends while waiting; an event loop coordinates tasks. Avoid blocking requests.get inside async code; use an async client or offload blocking calls. In notebooks use `await main()` instead of asyncio.run when an event loop is already running.

| Approach | Suitable workload |
|---|---|
| Threading | Blocking I/O |
| Asyncio | Concurrent non-blocking I/O |
| Multiprocessing | CPU-intensive Python computation |
| GPU | Numerical and neural network workloads |

The GIL in conventional CPython generally permits only one thread to execute Python bytecode per interpreter at a time. Native extensions may release it; free-threaded builds are also available. It does not rule out all parallelism.

### Context managers

`with` manages acquisition and cleanup, even on exceptions. Used for files, network clients and locks.

```python
with open('data.txt', encoding='utf-8') as file:
    content = file.read()
```

## 8. Type hints and Pydantic

Type hints describe expected types, help IDEs and static analysis, and are not normally enforced by Python at runtime. Pydantic parses and validates data at runtime; it may coerce compatible inputs unless strict validation is configured.

```python
def clean_documents(documents: list[str]) -> list[str]:
    return [d.strip() for d in documents if d.strip()]
result: str | None = None
```

Install: `python -m pip install pydantic`

```python
from pydantic import BaseModel, Field
from typing import Literal

class Recipe(BaseModel):
    title: str
    calories: int
    ingredients: list[str]

recipe = Recipe(title='Egg Curry', calories=350,
                ingredients=['eggs', 'onion', 'tomato'])
print(recipe.calories)  # 350
# calories='unknown' raises ValidationError

class Sentiment(BaseModel):
    label: Literal['positive', 'negative', 'neutral']
    score: int = Field(ge=1, le=5)
    theme: str

result = Sentiment(label='positive', score=5, theme='quality')
print(result.model_dump())
```

Methods: `model_dump` -> dictionary; `model_dump_json` -> JSON; `model_validate` validates Python objects; `model_validate_json` validates JSON; `model_json_schema` produces schema. Pydantic models can also have methods. Use them for APIs, tool arguments and structured outputs.

## 9. Exception handling

| Exception | Cause |
|---|---|
| ZeroDivisionError | Division by zero |
| IndexError | Invalid index |
| KeyError | Missing dictionary key |
| TypeError | Incompatible operation/type |
| ValueError | Invalid value |
| NameError | Undefined name |
| ModuleNotFoundError | Missing importable module |
| FileNotFoundError | Missing file |
| AttributeError | Missing attribute |
| ImportError | Import failure |
| SyntaxError | Invalid syntax |

```python
try:
    number = int('100')
except ValueError as error:
    print(error)
else:
    print('Conversion successful')
finally:
    print('Execution completed')

def validate_prompt(prompt):
    if not prompt.strip():
        raise ValueError('Prompt cannot be empty')
    return prompt
```

`try` runs risky logic; `except` handles matching errors; `else` runs if try completes without error; `finally` runs for cleanup. Unmatched exceptions propagate. Read tracebacks from the final exception upward to locate the failing call.

```python
import requests
try:
    response = requests.get('https://example.com/api', timeout=10)
    response.raise_for_status()
    data = response.json()
except requests.exceptions.Timeout:
    print('Timed out')
except requests.exceptions.ConnectionError:
    print('Network failure')
except requests.exceptions.RequestException as error:
    print(f'Request failed: {error}')
```

Production AI applications must handle invalid credentials, rate limits, transient server failures, empty responses, invalid structured output and invalid inputs. Retry only appropriate transient failures; use bounded retries and avoid silently swallowing errors.

## 10. Modules, packages and logging

A module is reusable Python code, often a .py file. A package groups modules under a namespace; regular packages commonly have an __init__.py file.

```python
# calculator.py
def add(a, b):
    return a + b
# main.py (separate file)
from calculator import add
print(add(10, 20))
```

Imports: `import math`, `from math import sqrt`, `import numpy as np`. Avoid wildcard imports. Standard library: os, json, math, datetime, sqlite3, asyncio, logging, pathlib, functools. Third-party packages: requests, numpy, pandas, pydantic, fastapi, torch, langchain, streamlit.

```python
def main():
    print('Application started')
if __name__ == '__main__':
    main()
```

This guard runs the entry point only when the module is executed directly, not imported.

```python
import logging
logging.basicConfig(level=logging.INFO)
logging.info('Application started')
logging.warning('Model response slow')
logging.error('API request failed')
```

Levels: DEBUG, INFO, WARNING, ERROR, CRITICAL. Do not log API keys or sensitive user data.

## 11. File handling and JSON

Modes: r reads, w writes/overwrites, a appends, x creates exclusively, rb reads binary, wb writes binary.

```python
with open('notes.txt', 'w', encoding='utf-8') as file:
    file.write('Learning Python for AI Engineering')
with open('notes.txt', 'r', encoding='utf-8') as file:
    print(file.read())
with open('notes.txt', 'a', encoding='utf-8') as file:
    file.write('\nNext topic: Machine Learning')
from pathlib import Path
path = Path('notes.txt')
if path.exists():
    print(path.read_text(encoding='utf-8'))
```

`read` reads remaining content; `readline` reads next line; `readlines` returns remaining lines; iteration is memory-efficient. Context managers close files automatically.

JSON is a text-based interchange format. Python dict is an in-memory object. JSON uses double-quoted strings, true/false/null rather than True/False/None.

```python
import json
data = {'model': 'Gemini', 'score': 0.95}
text = json.dumps(data)  # serialization to string
restored = json.loads(text)  # deserialization
with open('model.json', 'w', encoding='utf-8') as file:
    json.dump(data, file, indent=4)
with open('model.json', encoding='utf-8') as file:
    restored = json.load(file)
```

| Function | Direction |
|---|---|
| dump | Python object -> file |
| dumps | Python object -> string |
| load | File -> Python object |
| loads | String -> Python object |

### Document summarization pattern

```python
def summarize_document(file_path, llm):
    document = Path(file_path).read_text(encoding='utf-8')
    summary = llm(f'Summarize in three bullets:\n{document}')
    Path('summary.txt').write_text(summary, encoding='utf-8')
    return summary
```

Here llm is a callable returning text. For large documents, add chunking, retrieval and context management.

## 12. HTTP requests and APIs

An API is a defined interface for software communication. HTTP clients send requests to servers and receive responses, often in JSON.

| Method | Purpose |
|---|---|
| GET | Retrieve data |
| POST | Submit data or trigger processing |
| PUT | Replace or create at a specified URI |
| PATCH | Partially update |
| DELETE | Delete |

Install requests: `python -m pip install requests`

```python
import requests
url = 'https://api.open-meteo.com/v1/forecast'
params = {'latitude': 48.85, 'longitude': 2.35,
          'current': 'temperature_2m'}
response = requests.get(url, params=params, timeout=10)
response.raise_for_status()
data = response.json()
print(data['current']['temperature_2m'])
```

The temperature depends on the time of execution. `response.status_code` gives the code; `text` gives text; `content` gives bytes; `headers` gives headers; `json()` parses JSON; `raise_for_status()` checks HTTP failures.

```python
response = requests.post(
    'http://127.0.0.1:8000/analyze',
    json={'text': 'The product quality is excellent'},
    timeout=30)
response.raise_for_status()
print(response.json())
```

Requires a local server. The URL identifies the resource; query parameters provide options; headers provide metadata/authentication; the body submits data; timeouts limit network waiting. Use `headers={'Authorization': 'Bearer YOUR_TOKEN'}` when required by the service.

| Code | Meaning |
|---|---|
| 200 / 201 / 204 | OK / created / no content |
| 400 / 401 / 403 | Bad request / unauthenticated / forbidden |
| 404 / 422 | Not found / unprocessable content |
| 429 | Too many requests |
| 500 / 502 / 503 | Server error / bad gateway / unavailable |

Rate limits constrain requests or tokens. Exponential backoff increases delays (1, 2, 4, 8 seconds, for example). Respect Retry-After, add jitter, cap attempts and avoid retrying permanent errors. Consider idempotency for operations with side effects.

## 13. Environment variables and API keys

An API key is a credential. Do not hardcode or commit secrets. For local development use a .env file; in production use deployment secrets or a secret manager.

```text
# .env
GEMINI_API_KEY=your_api_key
GEMINI_MODEL=your_supported_model_id
```

```bash
python -m pip install python-dotenv
```

```python
import os
from dotenv import load_dotenv
load_dotenv()
api_key = os.getenv('GEMINI_API_KEY')
if not api_key:
    raise RuntimeError('API key is missing')
```

```text
# .gitignore
.env
.venv/
__pycache__/
*.pyc
```

Commit a .env.example with empty values instead. If a key is accidentally committed, revoke or rotate it immediately; deleting the latest copy does not remove it from Git history.

## 14. LLM integration

A large language model processes and generates text or other supported modalities. An application builds input, calls the model, validates the response and returns it.

| Term | Meaning |
|---|---|
| Token | Unit of model input/output |
| Prompt | Instruction or context |
| Completion | Generated output |
| Context window | Supported context capacity |
| Temperature | Sampling randomness control |
| Top-p | Cumulative probability sampling |
| Inference | Using a trained model |
| Hallucination | Unsupported or incorrect output |
| Embedding | Numerical vector representation |
| System instruction | High-level behavior instruction |
| Streaming | Progressive response chunks |

```bash
python -m pip install google-genai python-dotenv
```

```python
import os
from google import genai
from dotenv import load_dotenv
load_dotenv()
client = genai.Client(api_key=os.environ['GEMINI_API_KEY'])
response = client.models.generate_content(
    model=os.environ['GEMINI_MODEL'],
    contents='Explain machine learning simply.')
print(response.text)
```

Use a model identifier supported by your account and SDK. The following function uses the client above.

```python
def generate_recipe(ingredients: list[str], cuisine: str,
                    diet: str) -> str:
    prompt = f'''Generate a recipe.
Ingredients: {', '.join(ingredients)}
Cuisine: {cuisine}
Diet: {diet}
Include cooking instructions.'''
    response = client.models.generate_content(
        model=os.environ['GEMINI_MODEL'], contents=prompt)
    return response.text or 'No recipe generated'

print(generate_recipe(['eggs', 'onion', 'tomatoes'],
                      'Indian', 'Eggetarian'))
```

This combines functions, type hints, lists, strings, prompts and API calls. Use external APIs to provide fresh data that an LLM may not know; use deterministic code for calculations when possible.

## 15. Chatbot memory

Independent stateless LLM calls do not inherently retain previous requests. An application can send relevant previous messages or use a provider's stateful API.

```python
history = [
    {'role': 'user', 'content': 'My name is Alex'},
    {'role': 'assistant', 'content': 'Nice to meet you, Alex'},
    {'role': 'user', 'content': 'What is my name?'}
]
```

Provider message formats vary. Gemini example, using the client initialized earlier:

```python
class ChatBot:
    def __init__(self, client, model):
        self.client = client
        self.model = model
        self.history = []

    def chat(self, message: str) -> str:
        user = {'role': 'user', 'parts': [{'text': message}]}
        response = self.client.models.generate_content(
            model=self.model, contents=self.history + [user])
        answer = response.text
        if not answer:
            raise ValueError('Empty model response')
        self.history.extend([user, {
            'role': 'model', 'parts': [{'text': answer}]}])
        return answer

bot = ChatBot(client, os.environ['GEMINI_MODEL'])
print(bot.chat('My name is Alex'))
print(bot.chat('What is my name?'))
```

Memory types: buffer (all messages), window (recent messages), summary (compressed history), persistent (across sessions), retrieval-based (relevant history). Manage context length, cost, latency and user/session isolation. Do not share one mutable history across users.

## 16. Structured LLM outputs

Unstructured text is hard to parse reliably. Structured output uses a schema to define predictable fields. This enables database writes, agent routing, tool calls and automated reports.

```python
from pydantic import BaseModel, Field
from typing import Literal
from google.genai import types

class ReviewAnalysis(BaseModel):
    label: Literal['positive', 'negative', 'neutral']
    score: int = Field(ge=1, le=5)
    theme: str

response = client.models.generate_content(
    model=os.environ['GEMINI_MODEL'],
    contents='Analyze: The delivery was late.',
    config=types.GenerateContentConfig(
        response_mime_type='application/json',
        response_schema=ReviewAnalysis))
analysis = ReviewAnalysis.model_validate_json(response.text)
print(analysis.model_dump())
```

Illustrative output: `{'label': 'negative', 'score': 2, 'theme': 'delivery'}`. Validate output even when using schema-constrained generation; handle refusal, truncation and invalid output. Structural validity does not guarantee factual correctness or calibrated scores.

## 17. FastAPI fundamentals

FastAPI is a Python framework for web APIs, using type annotations, automatic validation, OpenAPI documentation and async support. It exposes AI models, RAG pipelines and agents as services.

```bash
python -m pip install 'fastapi[standard]'
```

Create main.py:

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
app = FastAPI()

@app.get('/')
def home():
    return {'message': 'My first AI API'}

@app.get('/margin')
def margin(revenue: float, expenses: float):
    if revenue <= 0:
        raise HTTPException(400, 'Revenue must be positive')
    profit = revenue - expenses
    return {'profit': profit, 'margin': profit/revenue*100}

class Review(BaseModel):
    text: str = Field(min_length=1)

@app.post('/analyze')
def analyze(review: Review):
    return {'received_review': review.text}

@app.get('/users/{user_id}')
def get_user(user_id: int):
    return {'user_id': user_id}
```

```bash
fastapi dev main.py
# or
python -m uvicorn main:app --reload
```

Open http://127.0.0.1:8000/docs for Swagger UI. GET /margin?revenue=50000&expenses=30000 returns profit 20000 and margin 40.0. Path parameters identify resources; query parameters provide options; request bodies carry structured inputs. A POST request to /analyze accepts JSON such as `{'text': 'Great product'}` (use double quotes in actual JSON).

```python
import asyncio
@app.get('/async')
async def async_endpoint():
    await asyncio.sleep(1)
    return {'message': 'Asynchronous'}
```

Async endpoints benefit from non-blocking I/O. Adding async alone does not make blocking operations non-blocking. Use an async SDK or a normal synchronous endpoint for blocking calls.

## 18. SQLite and database integration

SQLite is a lightweight relational database engine, usually backed by a local file. Python's sqlite3 module is part of the standard library.

```python
import sqlite3
from contextlib import closing

with closing(sqlite3.connect('feedback.db')) as conn:
    with conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY,
            text TEXT NOT NULL,
            label TEXT NOT NULL,
            score INTEGER
        )''')
        conn.execute('''INSERT INTO reviews (text, label, score)
                        VALUES (?, ?, ?)''',
                     ('Amazing product', 'positive', 5))
    for row in conn.execute('SELECT * FROM reviews'):
        print(row)
```

The connection context commits or rolls back transactions; closing closes the connection. A cursor can execute queries; fetchall retrieves rows; executemany inserts batches. Parameterized queries prevent SQL injection from input values.

```sql
SELECT * FROM reviews WHERE label = 'negative';
SELECT label, COUNT(*) AS total_reviews, AVG(score) AS average_score
FROM reviews GROUP BY label;
```

Terms: connection, cursor, primary key, transaction, commit, rollback, CRUD (create/read/update/delete), index. Relational databases store structured records and support SQL; vector databases support similarity search over embeddings. PostgreSQL with vector extensions can support both.

## 19. Virtual environments and dependencies

Projects may require incompatible library versions. Isolate dependencies for reproducibility. A virtual environment isolates Python packages; Docker isolates an application environment more broadly and is useful for deployment.

macOS / VS Code setup:

```bash
mkdir ai-project
cd ai-project
python3 -m venv .venv
source .venv/bin/activate
python -m pip install requests fastapi pydantic
which python
python --version
python -m pip freeze > requirements.txt
# To install elsewhere:
python -m pip install -r requirements.txt
deactivate
```

In VS Code, select Python: Select Interpreter and choose the project .venv interpreter. If ModuleNotFoundError persists after installation, the interpreter used to run code may differ from the interpreter used to install packages.

```bash
python -m pip show requests
python -c 'import sys; print(sys.executable)'
```

Using uv (after installation):

```bash
uv init
uv add requests fastapi pydantic
uv sync
uv run python main.py
```

pyproject.toml declares project configuration and dependencies; uv.lock records resolved dependencies; .venv stores the environment; .python-version specifies the requested interpreter version. Commit the project configuration and lockfile, not the virtual environment.

## 20. End-to-end project: Customer Feedback Intelligence System

Goal: accept reviews, analyze sentiment and themes with an LLM, display analytics and persist results. A useful extension for e-commerce is analyzing D2C product reviews and delivery complaints.

```text
Customer reviews
      |
Streamlit UI (input, results, dashboard)
      |
FastAPI (validation, business logic)
      |------------------|
Gemini API            SQLite
(structured output)   (saved reviews/history)
```

Suggested folder structure:

```text
customer-feedback-ai/
  main.py           # FastAPI routes
  app.py            # Streamlit UI
  schemas.py        # Pydantic models
  llm_service.py    # LLM integration
  database.py       # SQL storage
  config.py         # settings
  tests/
    test_api.py
    test_schemas.py
  data/sample_reviews.txt
  .env.example
  .gitignore
  pyproject.toml
  uv.lock
  README.md
```

Implementation flow: read one review per line; filter empty lines; POST each review to /analyze; validate output against ReviewAnalysis; aggregate label counts and scores; show results in Streamlit; save reports to SQLite using parameterized queries; load history. Use the schemas, API and database examples in Chapters 16-18 as building blocks.

Minimal frontend example (assumes an /analyze endpoint returning structured sentiment):

```python
import streamlit as st
import requests
st.title('Customer Feedback Analyzer')
reviews = st.text_area('One review per line')
if st.button('Analyze'):
    results = []
    for review in reviews.splitlines():
        if not review.strip():
            continue
        response = requests.post(
            'http://127.0.0.1:8000/analyze',
            json={'text': review}, timeout=30)
        response.raise_for_status()
        results.append(response.json())
    st.dataframe(results)
```

Illustrative dashboard: 200 reviews; 130 positive (65%), 20 neutral (10%), 50 negative (25%); average score 3.8/5. Example negative themes: delivery 20, quality 14, pricing 8, support 5, packaging 3. These are fictional data, not measured results.

Portfolio extensions: CSV upload, bounded concurrent processing, retry logic, tests, evaluation against manually labelled reviews, downloadable reports, latency and cost tracking, authentication and secure deployment. Later add RAG for historical complaints or LangGraph for recommendations. Document setup, architecture, limitations and examples in README.md. Publish to GitHub without secrets.

## Bonus: NumPy and Pandas for AI

NumPy supports numerical computation, multidimensional arrays, vectorization, broadcasting, reshape, axis operations and dot products.

```python
import numpy as np
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(a+b)  # [5 7 9]
print(a*b)  # [4 10 18]
print(np.dot(a,b))  # 32
```

Cosine similarity = dot(A, B) / (norm(A) * norm(B)). It compares directions of nonzero vectors: 1 same direction, 0 orthogonal, -1 opposite. Used in semantic search and RAG.

```python
a = np.array([1, 2, 3])
b = np.array([2, 4, 6])
similarity = np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print(round(similarity, 2))  # 1.0
```

Pandas manipulates structured datasets.

```python
import pandas as pd
df = pd.DataFrame({'review': ['Amazing', 'Bad quality', 'Average'],
                   'score': [5, 1, 3]})
print(df)
print(df['score'].mean())  # 3.0
```

Key operations: read_csv, head, info, describe, isna, dropna, fillna, groupby, merge, loc (labels), iloc (positions), drop_duplicates.

## 21. Python internals, object lifetime and advanced OOP

### 21.1 Call-by-sharing and object identity

Python evaluates arguments and binds local parameter names to the resulting objects. This is called **pass-by-assignment** or **call-by-sharing**. Mutation is visible through other references; rebinding a local name is not. Neither passing by value in the C sense nor passing a variable by reference accurately describes this behavior.

```python
def modify(items):
    items.append(3)       # mutates caller's object
    items = [99]          # rebinds only local name
    return items

original = [1, 2]
print(modify(original))   # [99]
print(original)           # [1, 2, 3]
```

`id(obj)` is unique among objects with overlapping lifetimes; it is not a portable memory-address guarantee. `is` tests identity; `==` invokes equality semantics. Never rely on integer or string interning for value comparisons. Use `is None`, not `== None`.

### 21.2 Hashing, hashability and dictionaries

A hash is an integer derived from an object. A hashable object has a stable hash during its lifetime and equal objects must have equal hashes. Unequal objects may have equal hashes (collisions). Dictionaries and sets use hash tables, resolving collisions by comparing keys. Typical lookups are efficient; pathological collisions can degrade performance. Dictionary iteration preserves insertion order; sets do not promise order.

```python
cache = {}
key = ('embedding-model', 'hello')
cache[key] = [0.2, 0.8]
print(cache[key])            # [0.2, 0.8]
# hash([1, 2])              # TypeError: unhashable list
# hash((1, [2]))            # TypeError: nested list
print(hash(1) == hash(True)) # True, because 1 == True
```

Strings, integers and tuples of hashable objects are normally hashable; lists, dictionaries and sets are not. A frozenset is immutable and hashable if its elements are hashable. Mutability and hashability are related but not identical: ordinary user-defined objects can be mutable and identity-hashable. If you implement value equality, define a compatible stable hash only if appropriate. Never modify fields used in a key's hash.

### 21.3 Memory management and garbage collection

Python manages object allocation automatically. In ordinary CPython builds, an object's reference count tracks references; objects are usually reclaimed when the count reaches zero. Cyclic garbage collection additionally finds unreachable cycles among tracked objects. These details are implementation-specific, not a guarantee of prompt finalization across all Python runtimes. CPython allocators may retain freed memory for reuse rather than immediately returning it to the OS.

```python
import gc
import weakref

class Session:
    pass

session = Session()
ref = weakref.ref(session)
alias = session
del session
print(ref() is None)  # False: alias still holds object
del alias
gc.collect()
print(ref() is None)  # True in this example
```

`del` removes a binding, not necessarily the object. Weak references do not keep a referent alive. A cycle such as `a = []; a.append(a)` may need cyclic GC after its external references disappear. Use context managers for deterministic resource cleanup rather than relying on object destruction. `sys.getsizeof()` reports shallow object size, not the full size of referenced objects; `tracemalloc` tracks Python allocations, not all native/GPU memory.

AI relevance: long-lived global chat histories, unbounded caches and retained tensors can increase memory use. Bound caches, drop unnecessary references, stream large data and measure memory before optimizing. GPU memory is managed separately by frameworks.

### 21.4 Closures, late binding and nonlocal

A closure retains access to variables in an enclosing lexical scope even after the outer function returns. It captures bindings, not necessarily snapshots of values.

```python
def make_counter():
    count = 0
    def increment():
        nonlocal count
        count += 1
        return count
    return increment

counter = make_counter()
print(counter(), counter())  # 1 2
```

`nonlocal` rebinds an existing enclosing-function variable; `global` targets module scope. A common interview trap is late binding in loops:

```python
functions = [lambda: i for i in range(3)]
print([f() for f in functions])  # [2, 2, 2]
fixed = [lambda i=i: i for i in range(3)]
print([f() for f in fixed])      # [0, 1, 2]
```

Closures underpin decorators, configured callbacks and model factories. A default argument captures the current value at function definition time.

### 21.5 Inheritance, MRO and super()

Method Resolution Order (MRO) is the order in which a class and its bases are searched for an attribute. Python uses C3 linearization to maintain a consistent ordering in multiple inheritance. `super()` delegates to the next implementation in the MRO, not necessarily the immediate parent.

```python
class Base:
    def run(self):
        return ['base']
class Logging(Base):
    def run(self):
        return ['log'] + super().run()
class Validation(Base):
    def run(self):
        return ['validate'] + super().run()
class Service(Logging, Validation):
    pass

print(Service().run())  # ['log', 'validate', 'base']
print([c.__name__ for c in Service.mro()])
# ['Service', 'Logging', 'Validation', 'Base', 'object']
```

Cooperative multiple inheritance needs compatible signatures and cooperative `super()` calls. Prefer composition when components do not have a meaningful is-a relationship. Overriding replaces inherited behavior; Python does not provide Java-style signature-based method overloading simply by defining the same method twice.

### 21.6 Dunder methods, properties and protocols

Special methods implement Python operations. `__new__` creates an instance, `__init__` initializes it, `__repr__` provides a developer-oriented representation, `__str__` a readable one, `__len__` supports len(), `__iter__` supports iteration, `__call__` makes an instance callable, `__eq__` defines equality, `__enter__`/`__exit__` implement synchronous context managers.

```python
class DocumentBatch:
    def __init__(self, docs):
        self.docs = list(docs)
    def __len__(self):
        return len(self.docs)
    def __iter__(self):
        return iter(self.docs)
    def __repr__(self):
        return f'DocumentBatch(size={len(self)})'
    def __call__(self):
        return [d.strip() for d in self.docs]

batch = DocumentBatch([' hello ', 'world'])
print(len(batch), batch())  # 2 ['hello', 'world']
```

A property exposes a method as an attribute while allowing validation. Name mangling (`__name`) helps avoid subclass collisions, not enforce security.

```python
class Config:
    def __init__(self, temperature):
        self.temperature = temperature
    @property
    def temperature(self):
        return self._temperature
    @temperature.setter
    def temperature(self, value):
        if not 0 <= value <= 1:
            raise ValueError('Expected value between 0 and 1')
        self._temperature = value
```

### 21.7 Dataclasses, slots and Pydantic

A dataclass generates boilerplate such as initialization, representation and equality from declared fields. It does not automatically validate types. Use `default_factory` for a separate mutable default per instance. `frozen=True` prevents normal attribute reassignment, not mutation of nested objects. `slots=True` typically removes the per-instance dictionary and reduces overhead; it can restrict dynamic attributes and has inheritance caveats.

```python
from dataclasses import dataclass, field

@dataclass(slots=True)
class AgentState:
    session_id: str
    history: list[str] = field(default_factory=list)

one = AgentState('a')
two = AgentState('b')
one.history.append('hello')
print(two.history)  # []
```

Use a dataclass for trusted internal state; use Pydantic for external API payloads, parsed LLM output and runtime validation. A plain dictionary is suitable for flexible ad hoc data but does not itself enforce a schema.

### 21.8 Duck typing, Protocol and unpacking

Duck typing means code depends on supported behavior rather than a specific concrete type. `typing.Protocol` describes structural interfaces for static checking.

```python
from typing import Protocol

class Model(Protocol):
    def generate(self, prompt: str) -> str: ...

def answer(model: Model, prompt: str) -> str:
    return model.generate(prompt)

class FakeModel:
    def generate(self, prompt: str) -> str:
        return 'test answer'

print(answer(FakeModel(), 'Hello'))  # test answer
```

Unpacking distributes iterable elements or mapping entries. Later dictionary entries override earlier keys.

```python
first, *middle, last = [1, 2, 3, 4]
print(first, middle, last)  # 1 [2, 3] 4
base = {'temperature': 0.2, 'limit': 100}
config = {**base, 'temperature': 0.7}
print(config)  # {'temperature': 0.7, 'limit': 100}
```

Positional-only parameters precede `/`; keyword-only parameters follow `*`. Example: `def run(prompt, /, *, timeout=10): ...`. This prevents ambiguous calling conventions.

## 22. NumPy: numerical programming for AI

Install: `python -m pip install numpy`. NumPy's ndarray is a multidimensional array with a dtype, shape, strides and underlying data buffer. Unlike Python lists of references, numerical ndarrays typically store homogeneous values efficiently. Vectorized operations execute loops in optimized native code; they are not always faster for tiny inputs or when huge temporary arrays are created.

### 22.1 Creation, shape and dtype

```python
import numpy as np

x = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32)
print(x.shape, x.ndim, x.size)  # (2, 3) 2 6
print(x.dtype, x.nbytes)        # float32 24
print(np.zeros((2, 3)))
print(np.ones((2, 3)))
print(np.arange(0, 6, 2))       # [0 2 4]
print(np.linspace(0, 1, 5))     # [0. .25 .5 .75 1.]
print(np.eye(2))                # identity matrix
```

Shape describes axis lengths; ndim counts axes; size is total elements. Float32 uses 4 bytes per value, float64 uses 8. Integer dtypes can overflow; floating point is approximate. Use `np.isclose` for numerical comparisons and `astype` for explicit conversion. Avoid object dtype for ordinary numeric computation.

### 22.2 Indexing, slicing, masks, views and copies

```python
x = np.arange(12).reshape(3, 4)
print(x[1, 2])          # 6
print(x[:, 1])          # [1 5 9]
print(x[0:2, 1:3])      # [[1 2], [5 6]]
print(x[x > 8])         # [9 10 11]
view = x[:, :2]
view[0, 0] = 99
print(x[0, 0])          # 99
copy = x[:, :2].copy()
copy[0, 0] = 0
print(x[0, 0])          # 99
```

Basic slicing usually produces a view sharing memory; advanced indexing (integer arrays and boolean masks) produces copies when reading. `reshape` may return a view or a copy depending on layout. `np.shares_memory(a,b)` tests shared memory. Advanced indexed assignment writes back into the target; it is not the same as modifying a previously extracted copy.

### 22.3 Reshape, transpose and axes

```python
x = np.array([[1, 2, 3], [4, 5, 6]])
print(x.reshape(3, 2))  # [[1 2], [3 4], [5 6]]
print(x.T)              # [[1 4], [2 5], [3 6]]
print(x.reshape(-1))    # [1 2 3 4 5 6]
print(x[:, None, :].shape)  # (2, 1, 3)
print(x.sum(axis=0))    # [5 7 9] collapse rows
print(x.sum(axis=1))    # [6 15] collapse columns
print(x.mean(axis=1, keepdims=True).shape)  # (2, 1)
```

Reshape preserves total element count; `-1` infers one dimension. Transpose permutes axes, not just shape. `np.squeeze` removes axes of length one; `np.expand_dims` adds one. `concatenate` joins along an existing axis; `stack` adds a new axis. In ML, shape `(batch, features)` is common; sequence tensors often have `(batch, tokens, hidden_size)`.

### 22.4 Broadcasting and vectorization

Broadcasting aligns dimensions from the right. Dimensions are compatible when equal or one is 1; missing leading dimensions behave like 1. The result uses the larger compatible size. It does not require physically copying the smaller operand.

```python
x = np.array([[1, 2, 3], [4, 5, 6]])
b = np.array([10, 20, 30])
print(x + b)  # [[11 22 33], [14 25 36]]
row_bias = np.array([100, 200])[:, None]
print(x + row_bias)  # [[101 102 103], [204 205 206]]
# x + np.array([1, 2]) would raise ValueError
```

Vectorization replaces explicit Python loops with array-level operations. `np.vectorize` is mainly a convenience wrapper and does not guarantee speed. Use ufuncs such as `np.exp`, `np.maximum` and boolean masks instead.

### 22.5 Linear algebra and numerical stability

`*` is elementwise multiplication; `@` is matrix multiplication; `np.dot` computes a dot product for 1D vectors (its higher-dimensional behavior differs from `@`).

```python
x = np.array([[1., 2.], [3., 4.]])
w = np.array([[0.5], [1.]])
print(x @ w)  # [[2.5], [5.5]]
print(x * x)  # [[1., 4.], [9., 16.]]
```

An affine neural network layer computes `X @ W + b`, with X shaped `(batch, in_features)`, W `(in_features, out_features)` and b `(out_features,)`.

```python
def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)

print(softmax(np.array([1000., 1001.])))
# [0.26894142 0.73105858]
```

Subtracting the maximum avoids exponential overflow for finite inputs. Softmax is not equivalent to sigmoid; softmax normalizes across classes. Handle non-finite values and empty inputs explicitly in robust code.

### 22.6 Distance, normalization and standardization

Euclidean distance is the length of the difference vector. Cosine similarity measures directional alignment (undefined for zero vectors). L2 normalization divides a vector by its norm. Standardization centers features and scales by standard deviation; min-max scaling maps values relative to a fitted range. Fit preprocessing only on training data to avoid leakage.

```python
a = np.array([1., 2., 3.])
b = np.array([2., 4., 6.])
print(np.linalg.norm(a - b))  # approximately 3.7417
cos = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(round(cos, 2))         # 1.0
X = np.array([[1., 5.], [3., 5.], [5., 5.]])
mean = X.mean(axis=0)
std = X.std(axis=0)
scale = np.where(std == 0, 1, std)
print((X - mean) / scale)
# [[-1.2247, 0], [0, 0], [1.2247, 0]] approx.
```

### 22.7 Randomness, aggregation and missing data

```python
rng = np.random.default_rng(42)
print(rng.normal(0, 1, size=(2, 3)).shape)  # (2, 3)
print(rng.integers(0, 10, size=5))
x = np.array([1., np.nan, 3.])
print(np.isnan(x))    # [False True False]
print(np.nanmean(x))  # 2.0
print(np.argmax([0.2, 0.9, 0.5]))  # 1
```

A seed helps reproducibility but does not guarantee identical results across all libraries, hardware and versions. `np.argmax` gives an index, not the maximum. NaN-aware aggregations can still produce NaN for all-missing slices. Check `np.isfinite` for NaN and infinities.

### 22.8 Worked AI example: ranking embeddings

```python
docs = np.array([[1., 0.], [0., 1.], [1., 1.]])
query = np.array([1., 0.])
norms = np.linalg.norm(docs, axis=1)
if np.linalg.norm(query) == 0 or np.any(norms == 0):
    raise ValueError('Zero vector has no cosine direction')
scores = (docs @ query) / (norms * np.linalg.norm(query))
print(np.round(scores, 3))      # [1.    0.    0.707]
print(np.argsort(-scores)[:2])  # [0 2]
```

This is brute-force semantic retrieval; a vector index is useful at scale. Embeddings must originate from compatible models and preprocessing.

## 23. Pandas: practical data preparation

Install: `python -m pip install pandas`. A Series is a one-dimensional labelled array; a DataFrame is a two-dimensional labelled table with potentially different column dtypes. Pandas aligns data by labels, which can surprise users expecting positional arithmetic.

### 23.1 Creating and inspecting data

```python
import pandas as pd

df = pd.DataFrame({'brand': ['A','A','B','B'],
                   'score': [5,3,2,4],
                   'price': [100, None, 200, 300]})
print(df.shape)         # (4, 3)
print(df['score'].mean())  # 3.5
print(df.head(2))
df.info()
print(df.describe())
```

`df['score']` is a Series; `df[['score']]` is a DataFrame. `loc` selects by label, `iloc` by position. Label slices with loc generally include the final label; positional slices with iloc exclude the end.

```python
print(df.loc[df['score'] >= 4, ['brand', 'score']])
print(df.iloc[:2, :2])
df.loc[df['score'] >= 4, 'sentiment'] = 'positive'
```

Use `.loc` for assignment rather than chained indexing such as `df[mask]['score'] = ...`, which may fail to update the original.

### 23.2 Missing values, duplicates and types

Missing values may be NaN, None, NaT or pd.NA depending on dtype. Use `isna()` rather than equality. Do not assume zero represents missing data.

```python
print(df.isna().sum())
clean = df.dropna(subset=['score']).drop_duplicates()
clean = clean.copy()
clean['price'] = clean['price'].fillna(clean['price'].median())
clean['score'] = pd.to_numeric(clean['score'], errors='coerce')
```

`dropna` removes records; `fillna` imputes values; `drop_duplicates(subset=...)` removes repeated records based on selected fields. Median imputation is illustrative: fit imputation statistics only on training data when preparing ML features. Nullable integer dtype `Int64` supports missing values.

### 23.3 Grouping, aggregation and pivot tables

```python
summary = df.groupby('brand').agg(
    average_score=('score','mean'),
    reviews=('score','size'))
print(summary)
# A: average_score=4.0, reviews=2
# B: average_score=3.0, reviews=2
print(pd.pivot_table(df, index='brand',
                     values='score', aggfunc='mean'))
```

GroupBy implements split-apply-combine. `size` counts rows, `count` counts nonmissing values. A pivot table reshapes aggregated data for reporting. Use `transform` to broadcast group-level statistics back to original rows.

### 23.4 Merge, join and concat

```python
brands = pd.DataFrame({'brand':['A','B'],
                       'category':['audio','fashion']})
merged = df.merge(brands, on='brand', how='left',
                  validate='many_to_one')
print(merged[['brand','category']])
combined = pd.concat([df.iloc[:2], df.iloc[2:]],
                     ignore_index=True)
```

Inner join keeps matching keys; left join keeps all left rows; right join keeps right rows; outer join keeps keys from both. `join` often aligns on index; `merge` commonly uses explicit keys; `concat` stacks or aligns tables along an axis. Duplicate keys on both sides can multiply rows; use `validate` and check row counts. Pandas may match null join keys, unlike typical SQL semantics.

### 23.5 Apply, map and vectorization

```python
df['score_scaled'] = df['score'] / 5
mapping = {'A':'audio', 'B':'fashion'}
df['category'] = df['brand'].map(mapping)
df['rating'] = df['score'].apply(lambda s: 'high' if s >= 4 else 'low')
```

Prefer vectorized operations where possible. Series.map transforms values using a mapping or function; apply executes a function along a Series or DataFrame axis. Row-wise apply can be slow for large datasets. Vectorized string methods use `.str`.

### 23.6 Encoding, scaling and outliers

```python
encoded = pd.get_dummies(df[['brand','score']],
                         columns=['brand'], dtype=int)
print(encoded.head())
q1, q3 = df['score'].quantile([0.25, 0.75])
iqr = q3 - q1
mask = df['score'].between(q1 - 1.5*iqr, q3 + 1.5*iqr)
print(df.loc[mask])
```

One-hot encoding creates indicator columns without assigning artificial order. For model training, use fitted encoders (e.g., scikit-learn OneHotEncoder with appropriate unknown-category handling), fitted scalers and pipelines so test data uses training transformations. Outlier detection is not an automatic deletion rule: unusual observations can be genuine and valuable. Prevent leakage from labels, future data, preprocessing or duplicate records across splits.

### 23.7 Files and memory-efficient processing

```python
# Requires an existing CSV with score column.
total = count = 0
for chunk in pd.read_csv('reviews.csv', chunksize=10000,
                         usecols=['score']):
    scores = pd.to_numeric(chunk['score'], errors='coerce')
    total += scores.sum()
    count += scores.count()
print(total / count if count else None)
```

CSV is text and portable but lacks rich type metadata; JSON is useful for nested API data; Parquet is a typed columnar format suitable for analytics (requires a compatible engine such as pyarrow). Use `usecols`, explicit dtypes, categorical columns, chunks and Parquet column selection to reduce memory. Do not average chunk means unless chunks have equal valid counts; accumulate totals and counts. Consider out-of-core systems for joins or groupings exceeding RAM.

## 24. Advanced concurrency and asynchronous Python

Concurrency means multiple tasks make progress over overlapping time periods; parallelism means simultaneous execution. I/O-bound work spends time waiting (network/disk); CPU-bound work spends time computing. Asyncio is cooperative: tasks yield control at await points. Threads share process memory; processes usually have separate address spaces and require serialization or explicit shared memory. Native NumPy operations may release the GIL; free-threaded CPython configurations differ from conventional builds.

### 24.1 Coroutine lifecycle and event loop

Calling an async function returns a coroutine object; it does not run the body immediately. Await it or schedule it as a task. The event loop schedules ready tasks and resumes them when awaited I/O completes. `asyncio.run` creates and manages a loop for a normal script; in a notebook with an existing event loop, use top-level `await main()` instead.

```python
import asyncio

async def model_call(prompt):
    await asyncio.sleep(0.2)  # simulated network I/O
    return prompt.upper()

async def main():
    task = asyncio.create_task(model_call('hello'))
    result = await task
    print(result)  # HELLO

asyncio.run(main())
```

`create_task` schedules a coroutine; `gather` collects results in input order. By default gather propagates an exception to its caller without automatically cancelling every other child. Python 3.11+ TaskGroup offers structured concurrency and cancels sibling tasks when a child fails with a non-cancellation exception. Keep references to tasks; avoid unobserved background exceptions.

### 24.2 Bounded concurrency, timeouts and cancellation

```python
import asyncio

async def batch(prompts):
    limit = asyncio.Semaphore(3)
    async def run(prompt):
        async with limit:
            return await asyncio.wait_for(model_call(prompt), 2)
    return await asyncio.gather(*(run(p) for p in prompts))

print(asyncio.run(batch(['a','b','c','d'])))
# ['A', 'B', 'C', 'D']
```

A semaphore limits simultaneous in-flight work, not requests per minute or token usage. For thousands of items, use a bounded queue and a fixed number of workers instead of creating all tasks at once. Set appropriate timeouts, propagate cancellation, close resources and respect provider quota. `wait_for` cancels the awaited operation on timeout and waits for cancellation; wall-clock time may exceed the nominal timeout.

### 24.3 Real asynchronous HTTP and streaming

Install `httpx` for an async HTTP client. Reuse clients to pool connections; do not instantiate a new client in every hot-loop iteration.

```python
import httpx

async def fetch_many(urls):
    limit = asyncio.Semaphore(5)
    async with httpx.AsyncClient(timeout=10) as client:
        async def fetch(url):
            async with limit:
                response = await client.get(url)
                response.raise_for_status()
                return response.text
        return await asyncio.gather(*(fetch(u) for u in urls))
```

An async generator combines `async def` with `yield`; consume it using `async for`. It is useful for LLM streaming, where partial tokens arrive over time. The following example simulates chunks, not an actual model call.

```python
async def stream():
    for token in ['Hello', ' ', 'world']:
        await asyncio.sleep(0.1)
        yield token

async def main():
    async for token in stream():
        print(token, end='', flush=True)

asyncio.run(main())  # Hello world
```

In FastAPI, avoid blocking the event loop with synchronous network calls. Use an async SDK, or use a synchronous endpoint or an appropriate thread offload for blocking I/O. Streaming endpoints must also handle client disconnection and avoid buffering the whole response unnecessarily.

### 24.4 Threads, processes and executors

```python
from concurrent.futures import ThreadPoolExecutor
import time

def blocking_io(x):
    time.sleep(0.1)
    return x * 2

with ThreadPoolExecutor(max_workers=4) as pool:
    print(list(pool.map(blocking_io, [1,2,3])))  # [2,4,6]
```

ThreadPoolExecutor is useful for blocking I/O; ProcessPoolExecutor can parallelize pure-Python CPU work. Process startup and serialization cost can outweigh gains for small tasks. Use top-level picklable functions and an import-safe main guard (especially on macOS and Windows).

```python
from concurrent.futures import ProcessPoolExecutor

def compute(n):
    return sum(i*i for i in range(n))

if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        print(list(pool.map(compute, [1000, 2000])))
```

For integrating blocking I/O into asyncio, `await asyncio.to_thread(blocking_io, 5)` is convenient. It does not make arbitrary CPU work faster under the conventional GIL.

### 24.5 Race conditions and synchronization

A race condition occurs when correctness depends on uncontrolled timing. Read-modify-write sequences can interleave. Threads use threading.Lock; coroutines within one loop use asyncio.Lock; processes may need IPC, database transactions or multiprocessing synchronization. A lock protects only code that consistently uses it.

```python
import threading

lock = threading.Lock()
counts = {'requests': 0}

def increment():
    with lock:
        counts['requests'] += 1
```

Avoid holding locks across slow network calls unnecessarily. Prefer per-session isolated state. A database transaction or distributed coordination may be needed when multiple server processes update shared state; a process-local lock is insufficient.

## 25. Testing, mocking and debugging

A unit test verifies a small component independently; an integration test checks interactions between components; an end-to-end test exercises a complete workflow. AI applications need both deterministic software tests and model evaluations (quality, robustness, cost, latency). Model outputs are not necessarily stable, so avoid exact-text assertions on live LLM responses unless appropriate.

### 25.1 Assertions and pytest

Install `python -m pip install pytest`. Keep code in importable modules and tests in files named `test_*.py`. An assertion checks a condition and raises AssertionError if false. Never use assert for validating external inputs or authorization because assertions may be disabled with optimization.

```python
# finance.py
def margin(revenue, expenses):
    if revenue <= 0:
        raise ValueError('Revenue must be positive')
    return (revenue - expenses) / revenue
```

```python
# test_finance.py
import pytest
from finance import margin

@pytest.mark.parametrize('revenue,expenses,expected', [
    (100, 40, 0.6), (100, 100, 0), (100, 150, -0.5)
])
def test_margin(revenue, expenses, expected):
    assert margin(revenue, expenses) == pytest.approx(expected)

def test_invalid_revenue():
    with pytest.raises(ValueError, match='positive'):
        margin(0, 10)
```

Run `python -m pytest -q`. Parametrization runs the same logic against several cases; `pytest.approx` handles floating-point tolerance. Add boundary cases, empty input, malformed types and failure paths.

### 25.2 Fixtures and temporary resources

A fixture supplies reusable setup and can perform teardown with yield. Default fixture scope is function-level, preventing unintended state sharing. Use `tmp_path` for isolated test files.

```python
import pytest

@pytest.fixture
def reviews(tmp_path):
    file = tmp_path / 'reviews.txt'
    file.write_text('Good\nBad\n', encoding='utf-8')
    return file

def test_reviews(reviews):
    assert reviews.read_text().splitlines() == ['Good', 'Bad']
```

### 25.3 Mocking and dependency injection for LLMs

A mock replaces an external dependency with a controllable test double. It makes tests fast, repeatable and independent of external credentials, network and billing. Use real integration tests separately; mocks do not prove provider compatibility.

```python
# service.py
def classify(text, model):
    result = model.generate(text)
    if result not in {'positive', 'negative', 'neutral'}:
        raise ValueError('Invalid label')
    return result
```

```python
# test_service.py
from unittest.mock import Mock
import pytest
from service import classify

def test_model_call():
    model = Mock()
    model.generate.return_value = 'positive'
    assert classify('Great', model) == 'positive'
    model.generate.assert_called_once_with('Great')

def test_invalid_output():
    model = Mock()
    model.generate.return_value = 'unknown'
    with pytest.raises(ValueError):
        classify('Great', model)

def test_timeout():
    model = Mock()
    model.generate.side_effect = TimeoutError('network')
    with pytest.raises(TimeoutError):
        classify('Great', model)
```

`return_value` controls the result; `side_effect` can raise an exception or provide a sequence of responses. Patch a name where the tested code looks it up, not necessarily where originally defined. Use AsyncMock for async dependencies. Dependency injection avoids unnecessary patching by passing dependencies explicitly.

### 25.4 FastAPI TestClient and schema tests

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field
from fastapi.testclient import TestClient

app = FastAPI()
class Review(BaseModel):
    text: str = Field(min_length=1)

@app.post('/analyze')
def analyze(review: Review):
    return {'text': review.text}

client = TestClient(app)

def test_valid():
    response = client.post('/analyze', json={'text': 'Great'})
    assert response.status_code == 200
    assert response.json()['text'] == 'Great'

def test_invalid():
    response = client.post('/analyze', json={'text': ''})
    assert response.status_code == 422
```

FastAPI dependency overrides can substitute an external model service in API tests. Reset overrides after tests. Validate output schemas, database writes and authentication failure paths. `pytest-cov` adds coverage reports (`python -m pytest --cov=your_package`); coverage indicates which code ran, not whether assertions are adequate.

### 25.5 Debugging workflow

Read a traceback from its final exception message upward to identify the failing call and line. Reproduce the smallest failing input; inspect values, types and shapes; isolate the failing component; fix the root cause and add a regression test. In VS Code, use a breakpoint, Variables, Watch, Step Into/Over and Call Stack. Python's built-in `breakpoint()` opens a debugger in suitable environments; common pdb commands are `n` (next), `s` (step), `p expression`, `c` (continue), `q` (quit).

```python
import logging
logger = logging.getLogger(__name__)

def parse_score(raw):
    try:
        return float(raw)
    except (TypeError, ValueError):
        logger.exception('Invalid score format')
        raise
```

Do not log sensitive raw prompts or secrets. `logger.exception` includes traceback when called inside an exception handler. If a module import fails, inspect `sys.executable`, check the package with `python -m pip show`, and select the correct environment. For NumPy errors, inspect `.shape` and `.dtype` at each stage.

## 26. Production Python: architecture, reliability and security

### 26.1 Separation of concerns and SOLID

Separation of concerns means assigning different responsibilities to separate components. A route validates inputs and returns HTTP responses; a service implements application logic; a repository manages storage; a provider adapter handles vendor-specific API details. This makes components independently testable.

| Principle | Meaning | AI example |
|---|---|---|
| Single responsibility | One main reason to change | Keep LLM calls separate from SQL |
| Open/closed | Extend without repeatedly editing stable logic | Add a new provider adapter |
| Liskov substitution | Subtypes honor the base contract | Any provider returns agreed result type |
| Interface segregation | Small focused interfaces | Separate embed and generate methods |
| Dependency inversion | High-level logic depends on abstractions | Inject a model interface into service |

SOLID is guidance, not a requirement to add classes everywhere. Functions and simple composition are often preferable to over-engineering.

### 26.2 Dependency injection, strategy and factory

Dependency injection supplies dependencies from outside rather than constructing them inside a consumer. Strategy encapsulates interchangeable algorithms behind a shared interface; factory centralizes construction decisions. In the example, the same service works with different model strategies. Responses are simulated.

```python
from typing import Protocol

class Provider(Protocol):
    def generate(self, prompt: str) -> str: ...

class LocalProvider:
    def generate(self, prompt):
        return 'Local: ' + prompt

class RemoteProvider:
    def generate(self, prompt):
        return 'Remote: ' + prompt

def make_provider(name: str) -> Provider:
    providers = {'local': LocalProvider, 'remote': RemoteProvider}
    if name not in providers:
        raise ValueError('Unknown provider')
    return providers[name]()

class AnswerService:
    def __init__(self, provider: Provider):
        self.provider = provider
    def answer(self, question: str) -> str:
        return self.provider.generate(question)

service = AnswerService(make_provider('local'))
print(service.answer('Hello'))  # Local: Hello
```

Adapter translates one interface into another (e.g., vendor response to internal schema). Singleton describes one instance within a particular scope. Python modules or application lifespan can often hold shared immutable configuration or connection pools. A singleton is not automatically thread-safe or unique across server processes; never use a global singleton to hold all users' conversation state.

### 26.3 Caching

Caching saves results to avoid repeating expensive work. Cache keys must cover inputs that affect output; use bounded sizes, appropriate expiration and invalidation. `functools.lru_cache` is an in-process bounded memoization cache for hashable arguments; it does not provide TTL or cross-process sharing.

```python
from functools import lru_cache

@lru_cache(maxsize=128)
def normalize(text):
    return text.strip().lower()

normalize(' AI ')
normalize(' AI ')
print(normalize.cache_info())  # hits=1, misses=1, ...
```

Use cache keys that include model version, configuration and tenant scope for embeddings or LLM results when appropriate. Do not cache sensitive content across users. Avoid caching mutable return objects that callers might modify. Do not directly decorate async functions with lru_cache because it caches coroutine objects rather than their awaited results.

### 26.4 Retries, backoff and resilience

A transient error may succeed on a later attempt; a permanent error (bad credentials, invalid inputs) generally should not be retried unchanged. Exponential backoff increases delay between attempts; jitter spreads retries across clients. Limit retries and overall deadlines, respect Retry-After and avoid duplicate side effects. The following generic example simulates a transient failure rather than hardcoding a provider-specific SDK exception.

```python
import random
import time

def retry(operation, attempts=3):
    if attempts < 1:
        raise ValueError('attempts must be positive')
    for attempt in range(attempts):
        try:
            return operation()
        except TimeoutError:
            if attempt == attempts - 1:
                raise
            delay = min(8, 2 ** attempt)
            time.sleep(random.uniform(0, delay))
```

Real HTTP clients have their own timeout exception classes. Retry only documented transient statuses/errors, often 429 and selected 5xx; do not retry a POST with non-idempotent effects without safeguards. Async retries use `await asyncio.sleep`, not `time.sleep`. A circuit breaker temporarily stops calls to a failing service; a fallback is a controlled alternative; an idempotency key can help prevent duplicate operations when supported.

### 26.5 Regular expressions for text processing

A regular expression is a pattern for searching or transforming text. Python's `re` supports raw string patterns (r'...'), character classes, repetition, groups and anchors.

| Pattern | Meaning |
|---|---|
| `\d` | Digit |
| `\w` | Word character |
| `\s` | Whitespace |
| `.` | Any character except newline by default |
| `+`, `*`, `?` | One or more, zero or more, optional |
| `^`, `$` | Start and end anchors |
| `[A-Z]` | Character range |
| `(...)` | Capturing group |

```python
import re
text = 'Order ID: AB-1234; score: 5'
match = re.search(r'Order ID: ([A-Z]{2}-\d{4})', text)
print(match.group(1) if match else None)  # AB-1234
print(re.findall(r'\d+', text))          # ['1234', '5']
print(re.sub(r'\s+', ' ', 'hello   world'))  # hello world
print(bool(re.fullmatch(r'[A-Z]{2}-\d{4}', 'AB-1234')))  # True
```

`match` begins at the start; `search` scans; `fullmatch` requires the whole string; `findall` collects matches; `sub` replaces. Greedy quantifiers match as much as possible; non-greedy forms such as `.*?` match as little as needed. Avoid complex backtracking patterns on untrusted long inputs; use JSON parsers for JSON, not regex. Regex is useful for simple log extraction, document cleanup and redaction patterns, but it is not a complete privacy filter.

### 26.6 Profiling and performance

Profile before optimizing. Wall-clock latency includes waiting; CPU time measures compute. Use `time.perf_counter` for elapsed durations, `timeit` for small benchmarks, `cProfile` for function-level profiling, and `tracemalloc` for Python memory allocation tracing.

```python
from time import perf_counter
import cProfile

def work():
    return sum(i*i for i in range(100000))

start = perf_counter()
work()
print(perf_counter() - start)  # varies by machine
cProfile.run('work()', sort='cumulative')
```

For slow AI apps, separate model latency, retrieval latency, serialization, database I/O and application compute. Optimize with batching, vectorization, connection pooling, bounded caching and concurrency when measurement supports it. Track p50/p95 latency, error rate, token usage and cost. Avoid optimizing minor Python loops while most time is spent waiting on the LLM.

### 26.7 Logging, configuration and code quality

```python
import logging
import os
from dataclasses import dataclass

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(name)s %(message)s')
logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class Settings:
    model: str
    timeout: float

settings = Settings(os.getenv('MODEL_ID', 'local-demo'),
                    float(os.getenv('TIMEOUT', '10')))
logger.info('Configured model=%s', settings.model)
```

Validate settings at startup (positive timeout, required secrets, valid model ID). Keep development, test and production settings separate; use environment variables and secret managers. Add correlation/request IDs and avoid logging confidential user content. Ruff checks lint rules and formats Python; mypy statically checks type annotations. Install them in development dependencies and run:

```bash
python -m pip install ruff mypy pytest
ruff check .
ruff format --check .
mypy your_package
python -m pytest
```

Pin or lock dependencies for repeatable deployment, review vulnerability advisories, and run checks in CI. Type checking does not replace runtime validation or tests.

### 26.8 Security fundamentals for AI applications

Treat all user text, retrieved documents and model-generated tool arguments as untrusted. Validate schemas and business constraints, authenticate users and authorize actions server-side. Use parameterized SQL, allowlisted tools and restricted network destinations. Do not execute arbitrary model-generated code or shell commands. Prevent path traversal by resolving file paths and ensuring they remain under the intended directory. Limit request size, rate, token budgets and concurrency. Keep API keys out of code, logs and Git; use TLS, least privilege, access isolation and safe error messages.

```python
from pathlib import Path

def safe_document(root, name):
    root = Path(root).resolve()
    candidate = (root / name).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError('Path outside document directory')
    return candidate
```

This is a basic path containment check; adversarial concurrent filesystem changes may require stronger filesystem-level controls. Prompt injection is when untrusted text attempts to override application instructions. System prompts and schema validation alone do not secure privileged actions: enforce authorization, tool permissions and explicit confirmation for sensitive operations outside the model.


## 50 Python interview questions for AI engineers

These are prioritized study questions for fresher/junior roles, not a statistically verified ranking. Practice explaining each answer and writing the example without assistance.

### 1. What is dynamic typing? Is Python strongly typed?

Types belong to objects and are determined at runtime. Names can reference objects of different types. Python is strongly typed because incompatible operations generally require explicit conversion. Example: `x = 10; x = 'AI'` is valid; `'10' + 5` raises TypeError.

### 2. Mutable vs immutable objects?

Mutable objects can change in place (list, dict, set). Immutable objects cannot (str, int, tuple). A tuple may hold a mutable object. Example: `a = [1, 2]; a.append(3)` succeeds; assigning to a tuple index raises TypeError.

### 3. Lists vs tuples vs sets vs dictionaries?

Lists are ordered and mutable; tuples ordered and immutable; sets unique and unordered; dicts key-value mappings with insertion order. Average membership is O(n) for lists/tuples and O(1) for sets/dict keys. AI use cases: message history, image dimensions, deduplication and configuration respectively.

### 4. Difference between == and is?

Equality versus identity. `a = [1, 2]; b = [1, 2]` gives `a == b` True and `a is b` False. Use `is None` for None checks.

### 5. Shallow vs deep copy?

Shallow copies duplicate the outer object but share nested references. Deep copies recursively copy nested objects. For `a = [[1, 2]]`, changing `a[0][0]` also changes nested contents of `copy.copy(a)` but not `copy.deepcopy(a)`.

### 6. Explain *args and **kwargs.

Extra positional arguments are collected into a tuple; extra keyword arguments into a dict. Common in model wrappers and decorators.

```python
def config(*args, **kwargs):
    print(args, kwargs)
config('Gemini', temperature=.7)
```

### 7. Why avoid mutable default arguments?

Defaults are evaluated once when defining the function. A list default may retain state across calls, potentially leaking user histories. Initialize inside the function instead.

```python
def chat(message, history=None):
    if history is None:
        history = []
    history.append(message)
    return history
```

### 8. List comprehension vs generator expression?

A list comprehension creates a list eagerly; a generator expression produces values lazily, often using less memory. Compare `[x*x for x in range(1000)]` and `(x*x for x in range(1000))`.

### 9. Explain iterable, iterator, generator and yield.

An iterable supplies an iterator; an iterator maintains state and yields next values; a generator is an iterator that suspends at yield and resumes on demand. Useful for token streaming and large files.

```python
def stream_tokens():
    yield 'Hello'
    yield 'World'
for token in stream_tokens():
    print(token)
```

### 10. What are decorators? Why use them in AI?

Decorators wrap or transform functions or classes. Use for logging, timing, retries, caching, authentication and FastAPI routes. Example: `@app.get('/predict')` registers an endpoint. See the runnable logger example in Chapter 7.

### 11. Explain the four pillars of OOP.

Encapsulation bundles configuration and behavior; inheritance reuses base implementations; polymorphism enables different model providers with a common generate interface; abstraction hides provider details. See Chapter 6 for a provider class example.

### 12. What is the GIL? Threading vs multiprocessing?

In conventional GIL-enabled CPython, generally one thread executes Python bytecode per interpreter at a time. Threading suits blocking I/O; multiprocessing can parallelize CPU-bound pure Python. Native extensions can release the GIL and free-threaded builds are available.

### 13. What is async/await and why use it for LLMs?

Async functions define coroutines; await suspends while awaiting operations, allowing others to progress. Overlap independent network requests to improve throughput. Use asyncio.gather, async clients and bounded concurrency. See Chapter 7.

### 14. Explain exception handling and handling LLM API failures.

try runs risky code; except handles matching exceptions; else runs on success; finally performs cleanup. Distinguish authentication failures, timeouts, rate limits, server errors and invalid model outputs. Use bounded retries for transient errors and log appropriately.

```python
try:
    result = 10 / 0
except ZeroDivisionError as e:
    print(e)
finally:
    print('Completed')
```

### 15. Type hints vs Pydantic?

Type hints describe expected types without ordinary runtime enforcement. Pydantic parses and validates at runtime. Useful for tool arguments, FastAPI and LLM outputs.

```python
from pydantic import BaseModel
class Prediction(BaseModel):
    label: str
    score: float
p = Prediction(label='positive', score=.95)
```

### 16. What is JSON? Serialization and deserialization?

JSON is a text interchange format. Serialization produces JSON; deserialization parses it. dump/load work with files; dumps/loads with strings.

```python
import json
text = json.dumps({'score': .9})
print(json.loads(text)['score'])  # 0.9
```

### 17. What is a REST API? GET, POST and status codes?

REST is an architectural style based on resources, representations and stateless communication. GET retrieves; POST submits for processing. Know 200, 400, 401, 404, 429 and 500. Use timeouts and raise_for_status with requests.

### 18. How would you implement LLM conversational memory?

Store ordered user/model messages, send relevant history on each request or use a stateful API, isolate sessions and manage context with truncation, summaries or retrieval. See ChatBot class in Chapter 15.

### 19. How would you reliably obtain structured LLM output?

Define a JSON Schema/Pydantic model, use provider-supported structured generation, validate the output and handle parsing failures, refusal and truncation. Schema compliance does not guarantee factual accuracy. See Chapter 16.

### 20. How would you build and deploy an end-to-end AI app?

Define schemas, implement a model service and business logic, expose FastAPI endpoints, add storage and frontend, then test, evaluate and monitor. Manage secrets and dependencies, authenticate users, handle errors and package for deployment. Explain the project architecture in Chapter 20.

### 21. How does CPython manage memory?
Reference counting and cyclic garbage collection reclaim unreachable objects; an allocator may retain memory. Other implementations differ. See 21.3.

### 22. Does del immediately destroy an object?
No. It removes a binding or collection entry. Other references may keep the object alive. Use context managers for deterministic cleanup.

### 23. What makes an object hashable?
A stable hash and compatible equality semantics. Equal objects must have equal hashes. Tuples containing lists are unhashable; collisions are possible.

### 24. How does a dictionary work internally?
A hash table locates candidate keys using hashes and resolves collisions using equality. It preserves insertion order and has efficient average-case lookups.

### 25. Is Python pass-by-value or pass-by-reference?
Call-by-sharing: parameters refer to the same objects passed by the caller. Mutation is visible; rebinding a parameter does not rebind the caller's variable.

### 26. What is a closure and what is late binding?
A closure retains enclosing bindings. Loop-created lambdas can refer to the final loop value; default parameters can capture each value separately. See 21.4.

### 27. What is MRO and how does super work?
MRO orders class searches using C3 linearization. super delegates to the next class in that order, not necessarily a direct parent.

### 28. What are dunder methods?
Special methods implement language protocols such as iteration, length, equality, calling and context management. Example: len(obj) invokes its length protocol.

### 29. Dataclass vs Pydantic vs dictionary?
Dataclasses reduce boilerplate for typed internal state; Pydantic adds runtime validation and serialization; dictionaries offer flexible key-value storage without schema enforcement.

### 30. What is duck typing?
Code uses objects based on supported operations rather than requiring a concrete class. Protocols can describe such interfaces for static checking.

### 31. What are __slots__ and frozen dataclasses?
Slots can reduce per-object overhead and restrict dynamic attributes. Frozen dataclasses prevent ordinary attribute reassignment, but nested mutable values may still change.

### 32. Why use NumPy instead of Python lists?
Numeric arrays provide homogeneous storage and optimized array operations. Lists store object references and support heterogeneous values. Array vectorization is often faster for large numeric workloads.

### 33. Explain broadcasting with an example.
Align shapes from the right; each pair must be equal or one must be 1. A (2,3) array plus a (3,) vector produces (2,3). Incompatible shapes raise an error.

### 34. What is a NumPy view versus copy?
Views share storage; copies have independent data. Basic slicing typically yields a view and advanced indexing yields a copy. Reshape can do either.

### 35. How do you process data larger than RAM?
Stream data with generators, batch inputs, use chunked CSV reads, memory maps or out-of-core tools. Aggregate totals and counts instead of blindly averaging batch means.

### 36. How would you handle 1,000 LLM requests?
Use an async client with connection pooling, bounded queue/workers, timeouts, quota-aware rate limiting and controlled retries. A semaphore bounds concurrency but not request rate.

### 37. What are race conditions and how do you prevent them?
Correctness depends on scheduling order. Use appropriate locks, isolated state or transactions. Thread-local/process-local locks do not synchronize distributed servers.

### 38. How can you test an AI application without a real LLM?
Inject a mock or fake model returning deterministic responses. Test valid and invalid schemas, exceptions, retries and API routes; separately run real-provider integration tests and model evaluations.

### 39. What is dependency injection and how is it related to SOLID?
Pass dependencies into a service rather than instantiate them inside it. This supports dependency inversion and allows alternative providers and test doubles without changing business logic.

### 40. How do you optimize a slow AI application?
Measure first; distinguish compute from I/O and model latency. Use profiling, batching, vectorization, pooling, caching and bounded concurrency as appropriate. Verify improvements with representative workloads.

### 41. Explain axis=0 and axis=1 in a 2D NumPy array.
Axis 0 collapses the row dimension, returning per-column aggregates; axis 1 collapses columns, returning per-row aggregates. keepdims retains reduced dimensions of size one.

### 42. How do you prevent preprocessing data leakage?
Split data before fitting imputers, scalers or encoders. Fit on training data only and transform validation/test data with fitted objects. Watch duplicate records and future information.

### 43. What is the difference between loc and iloc?
loc selects by labels (label slices typically include the stop); iloc selects by integer positions (stop excluded). Use loc for explicit assignment.

### 44. How do merge, join and concat differ?
Merge combines rows by key, join often uses index alignment, concat stacks or aligns objects on an axis. Validate join cardinality to avoid unexpected row multiplication.

### 45. What is the difference between concurrency and parallelism?
Concurrency overlaps task progress; parallelism performs work simultaneously. Async I/O, threads, processes and native compute have different scheduling and memory properties.

### 46. What happens when you call an async function without await?
It returns a coroutine object without executing its body. Await it or schedule it as a task. An unawaited coroutine may generate a runtime warning.

### 47. How do you handle rate limits and retries?
Respect provider limits and Retry-After, use bounded exponential backoff with jitter and retry only transient failures. Avoid retrying non-idempotent effects without safeguards.

### 48. What is a pytest fixture and how does mocking work?
A fixture supplies reusable setup/teardown. Mocks replace dependencies with controllable results or exceptions and verify interactions. Patch where a name is looked up, or inject the dependency.

### 49. How do you secure an AI backend?
Authenticate and authorize server-side, validate inputs and outputs, restrict tool privileges, parameterize queries, isolate user state, protect secrets, and enforce quotas. Treat model output and retrieved content as untrusted.

### 50. How do you use regex safely in a text pipeline?
Use raw patterns and the correct matching method, validate expected formats with fullmatch, and avoid pathological backtracking on untrusted input. Parse structured formats with their native parsers instead of regex.


## Coding practice exercises

- [ ] Count word frequencies with a dictionary.
- [ ] Deduplicate while preserving order.
- [ ] Reverse a string with slicing.
- [ ] Sort model predictions by confidence.
- [ ] Find the most frequent list element.
- [ ] Flatten a nested list.
- [ ] Write an execution-time decorator.
- [ ] Process a large text file with a generator.
- [ ] Create a Pydantic LLM response schema.
- [ ] Build an API client with retries and error handling.
- [ ] Implement chatbot memory using a class.
- [ ] Calculate cosine similarity.
- [ ] Execute concurrent asynchronous API requests.
- [ ] Build a FastAPI sentiment analysis endpoint.
- [ ] Build the end-to-end feedback analyzer.

## Advanced practice checklist

- [ ] Explain object lifetime, hashing, call-by-sharing, MRO and closures with output predictions.
- [ ] Implement a dataclass and provider protocol with isolated state.
- [ ] Work through NumPy shape, broadcasting, masks, views, normalization and embedding ranking.
- [ ] Clean and aggregate a Pandas dataset; merge with cardinality validation; process a CSV in chunks.
- [ ] Implement bounded asynchronous requests with timeout and cancellation.
- [ ] Write pytest fixtures, parameterized tests, mocks and FastAPI endpoint tests.
- [ ] Refactor a model service with dependency injection, logging and secure configuration.
- [ ] Add bounded retries, caching and profiling; explain security tradeoffs.

## Official learning resources

- [Python tutorial](https://docs.python.org/3/tutorial/) and [standard library](https://docs.python.org/3/library/)
- [PEP 8](https://peps.python.org/pep-0008/) and [typing](https://docs.python.org/3/library/typing.html)
- [Pydantic](https://docs.pydantic.dev/), [Requests](https://requests.readthedocs.io/), [asyncio](https://docs.python.org/3/library/asyncio.html)
- [FastAPI](https://fastapi.tiangolo.com/tutorial/), [Gemini API](https://ai.google.dev/gemini-api/docs), [Streamlit](https://docs.streamlit.io/)
- [NumPy](https://numpy.org/doc/), [Pandas](https://pandas.pydata.org/docs/), [uv](https://docs.astral.sh/uv/), [pytest](https://docs.pytest.org/)

- [Python data model](https://docs.python.org/3/reference/datamodel.html), [garbage collector](https://docs.python.org/3/library/gc.html), [dataclasses](https://docs.python.org/3/library/dataclasses.html) and [regular expressions](https://docs.python.org/3/library/re.html).
- [NumPy user guide](https://numpy.org/doc/stable/user/), [Pandas user guide](https://pandas.pydata.org/docs/user_guide/), [concurrent futures](https://docs.python.org/3/library/concurrent.futures.html), [unittest.mock](https://docs.python.org/3/library/unittest.mock.html), [Ruff](https://docs.astral.sh/ruff/) and [mypy](https://mypy.readthedocs.io/).

## Python mastery checklist

- [ ] Variables, types, operators, strings and f-strings
- [ ] Lists, tuples, sets and dictionaries
- [ ] Conditions, loops and comprehensions
- [ ] Functions, arguments and scope
- [ ] OOP and four pillars
- [ ] Shallow/deep copy, lambda, map and filter
- [ ] Iterators, generators and decorators
- [ ] Exceptions and context managers
- [ ] Asyncio, threading and GIL
- [ ] Type hints and Pydantic
- [ ] Files, JSON and HTTP requests
- [ ] Environment variables, virtual environments and uv
- [ ] LLM integration, chatbot memory and structured output
- [ ] FastAPI, SQLite and SQL
- [ ] NumPy and Pandas
- [ ] Logging, tests and end-to-end application

## Recommended learning sequence after Python

1. Python, Git and GitHub.
2. NumPy, Pandas, statistics, probability and linear algebra.
3. Machine learning: regression, classification, ensembles and evaluation.
4. Deep learning: neural networks, backpropagation and PyTorch.
5. NLP and transformers: tokenization, embeddings and attention.
6. Generative AI: inference, prompting, structured output and tool calling.
7. FastAPI: backend development, databases and async programming.
8. LangChain and RAG: document processing, vector search and retrieval.
9. LangGraph and MCP: state, agents and tools.
10. Deployment and LLMOps: Docker, cloud, monitoring and evaluation.

Learn basic FastAPI early by building a small project if helpful. Do not wait to memorize every Python feature before starting ML. Practice reading unfamiliar code, debugging, modifying applications and explaining decisions.
