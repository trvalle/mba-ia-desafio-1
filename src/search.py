PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""

def build_context(results):
  """Concatena o conteúdo dos documentos retornados na busca."""
  if not results:
    return ""

  contents = []
  for doc, _score in results:
    if doc and getattr(doc, "page_content", None):
      contents.append(doc.page_content)

  return "\n\n".join(contents)


def render_prompt(contexto: str, pergunta: str) -> str:
  """Gera o prompt final com o contexto e a pergunta do usuário."""
  return PROMPT_TEMPLATE.format(contexto=contexto, pergunta=pergunta)


def run_similarity_search(vector_store, query: str, k: int = 10):
  """Executa busca por similaridade e retorna documentos com score."""
  return vector_store.similarity_search_with_score(query, k=k)