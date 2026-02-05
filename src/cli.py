import sys
import os

# Add the project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import click
from src.ingest import process_documents
from src.vector_store import add_documents_to_index, load_index
from src.retrieval import get_retrieval_chain

@click.group()
def cli():
    pass

@cli.command()
@click.option('--dir', required=True, help='Directory containing PDFs to ingest')
def ingest(dir):
    """Ingest PDFs from a directory."""
    click.echo(f"Ingesting PDFs from {dir}...")
    chunks = process_documents(dir)
    if chunks:
        add_documents_to_index(chunks)
        click.echo("Ingestion complete.")
    else:
        click.echo("No documents found or processed.")

@cli.command()
@click.argument('question')
def query(question):
    """Query the PDF knowledge base."""
    vector_store = load_index()
    if not vector_store:
        click.echo("Index not found. Please run 'ingest' first.")
        return

    chain = get_retrieval_chain(vector_store)
    response = chain({"query": question})
    
    click.echo(f"\nAnswer: {response['result']}\n")
    click.echo("Sources:")
    for doc in response['source_documents']:
        click.echo(f"- {doc.metadata.get('source', 'Unknown')} (Page {doc.metadata.get('page', 'Unknown')})")

if __name__ == '__main__':
    cli()
