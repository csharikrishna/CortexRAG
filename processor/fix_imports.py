import os
import re

modules = {
    'config': 'core.config',
    'logger': 'core.logger',
    'docloader': 'loaders.docxloader',   # old alias → canonical name
    'docxloader': 'loaders.docxloader',
    'pdfloader': 'loaders.pdfloader',
    'text_utils': 'utils.text_utils',
    'postprocessing': 'utils.postprocessing',
    'metadata_extractor': 'extractors.metadata_extractor',
    'data_extractor': 'extractors.data_extractor',
    'reference_extraction': 'extractors.reference_extraction',
    'section_slicer': 'extractors.section_slicer',
    'boundary_matcher': 'extractors.boundary_matcher',
    'chunking': 'indexing.chunking',
    'embedding': 'indexing.embedding',
    'similarity': 'indexing.similarity',
    'reporting': 'indexing.reporting',
    'graphdb': 'databases.graphdb',
    'weaviate_store': 'databases.weaviate_store',
}

def update_imports(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()

    original_content = content

    for old_mod, new_mod in modules.items():
        # import module
        content = re.sub(
            rf'^\s*import\s+{old_mod}\b',
            lambda m: m.group(0).replace(old_mod, new_mod),
            content,
            flags=re.MULTILINE
        )

        # import module.submodule
        content = re.sub(
            rf'^\s*import\s+{old_mod}\.',
            lambda m: m.group(0).replace(old_mod, new_mod),
            content,
            flags=re.MULTILINE
        )

        # from module import ...
        content = re.sub(
            rf'^\s*from\s+{old_mod}\b',
            lambda m: m.group(0).replace(old_mod, new_mod),
            content,
            flags=re.MULTILINE
        )

    if content != original_content:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f'Updated: {file_path}')

for root, _, files in os.walk('.'):
    for file in files:
        if file.endswith('.py'):
            update_imports(os.path.join(root, file))
