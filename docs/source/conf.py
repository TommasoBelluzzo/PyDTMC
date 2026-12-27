# -*- coding: utf-8 -*-


###########
# IMPORTS #
###########

# Standard

import datetime as _dt
import os.path as _osp
import re as _re
import sys as _sys
import typing as _tp

# Libraries

import docutils.nodes as _dun
import sphinx.addnodes as _san
import sphinx.ext.intersphinx as _spei
import sphinx.transforms.post_transforms as _sppt

try:
    from sphinx_autodoc_typehints import format_annotation as _format_annotation
except ImportError:
    # noinspection PyProtectedMember
    from sphinx_autodoc_typehints._render import format_annotation as _format_annotation


##################
# REFERENCE PATH #
##################

_sys.path.insert(0, _osp.abspath('../..'))


###############
# INFORMATION #
###############

_base_directory = _osp.abspath(_osp.dirname(__file__))
_init_file = _osp.join(_base_directory, '../../pydtmc/__init__.py')

with open(_init_file, mode='r', encoding='utf-8') as _file:

    _file_content = _file.read()

    _matches = _re.search(r'^__version__ = \'(\d+\.\d+\.\d+)\'$', _file_content, flags=_re.MULTILINE)
    _version = _matches.group(1)

    _matches = _re.search(r'^__title__ = \'([A-Z]+)\'$', _file_content, flags=_re.IGNORECASE | _re.MULTILINE)
    _title = _matches.group(1)

    _matches = _re.search(r'^__author__ = \'([A-Z ]+)\'$', _file_content, flags=_re.IGNORECASE | _re.MULTILINE)
    _author = _matches.group(1)

project = _title
project_title = project + ' Documentation'
project_copyright = f'2019-{_dt.datetime.now().strftime("%Y")}, {_author}'
author = _author
version = _version
release = _version


##############
# EXTENSIONS #
##############

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.coverage',
    'sphinx.ext.doctest',
    'sphinx.ext.ifconfig',
    'sphinx.ext.intersphinx',
    'sphinx.ext.mathjax',
    'sphinx.ext.napoleon',
    'sphinx.ext.todo',
    'sphinx.ext.viewcode',
    'sphinx_autodoc_typehints',
    'sphinx_rtd_theme'
]


#################
# CORE SETTINGS #
#################

# Base

master_doc = 'index'
source_suffix = '.rst'
source_encoding = 'utf-8'
exclude_patterns = ['_build', 'mmt-*.dat']
templates_path = ['_templates']
pygments_style = 'sphinx'
nitpick_ignore = []
toc_object_entries = False

linkcheck_ignore = [
    r'hidden_markov_model\.html',
    r'markov_chain\.html',
    r'.*10\.1002/047174882X$',
    r'.*10\.1002\/nla\.1967',
    r'.*10\.1002/\(SICI\)1098',
    r'.*10\.1017/CBO9780511810633$',
    r'.*10\.1017/\S0305004100033193',
    r'.*10\.1063/1\.1530990$',
    r'.*10\.1063/1\.1699114$',
    r'.*10\.1063/1\.1703954$',
    r'.*10\.1063/1\.3489888$',
    r'.*10\.1063/1\.3565032$',
    r'.*10\.1063/1\.4934536$',
    r'.*10\.1080/10618600\.2022\.2102026$',
    r'.*10\.1093/biomet/57\.1\.97$',
    r'.*10\.1093/genetics/16\.2\.97$',
    r'.*10\.1103/RevModPhys\.48\.571$',
    r'.*10\.1111/j\.2517-6161\.1995\.tb02021\.x$',
    r'.*10\.1137/070699500$',
    r'.*10\.1142/4669$',
    r'.*10\.1198/jcgs\.2011',
    r'.*10\.1287/opre\.33\.5\.1107$',
    r'.*10\.2307/3212261$',
    r'https://mitpress\.mit\.edu/9780262012010/dynamic-economics/$'
]

# InterSphinx

intersphinx_aliases = {
    ('py:class', 'matplotlib.axes._axes.Axes'): ('py:class', 'matplotlib.axes.Axes'),
    ('py:class', 'networkx.classes.digraph.DiGraph'): ('py:class', 'networkx.DiGraph'),
    ('py:class', 'networkx.classes.digraph.MultiDiGraph'): ('py:class', 'networkx.MultiDiGraph'),
    ('py:class', 'networkx.classes.multidigraph.MultiDiGraph'): ('py:class', 'networkx.MultiDiGraph'),
    ('py:class', 'scipy.sparse.base.spmatrix'): ('py:class', 'scipy.sparse.spmatrix')
}

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
    'matplotlib': ('https://matplotlib.org/stable/', None),
    'networkx': ('https://networkx.org/documentation/stable/', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'pandas': ('https://pandas.pydata.org/pandas-docs/stable/', None),
    'pytest': ('https://docs.pytest.org/en/latest/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None)
}

# Autodoc

autodoc_default_options = {
    'inherited-members': False,
    'no-undoc-members': True
}

autoclass_content = 'both'
autodoc_class_signature = 'mixed'
autodoc_member_order = 'bysource'
autodoc_docstring_signature = True
autodoc_typehints = 'none'
autodoc_typehints_format = 'short'

# Autodoc Typehints

simplify_optional_unions = True
always_use_bars_union = True
typehints_fully_qualified = False
typehints_use_rtype = False


#####################
# DOCUMENT SETTINGS #
#####################

# ePub

epub_title = project
epub_exclude_files = ['search.html', 'llms.txt']

# HTML

html_copy_source = False
html_domain_indices = False
html_last_updated_fmt = '%b %d, %Y'
html_short_title = ''
html_show_sourcelink = False
html_show_sphinx = False
html_static_path = ['_static']
html_extra_path = ['../../llms.txt'] if _osp.isfile(_osp.join(_base_directory, '../../llms.txt')) else []
html_style = 'css/style.css'
html_theme = 'sphinx_rtd_theme'
html_theme_options = {'language_selector': False, 'version_selector': False}
html_title = ''

# LaTeX

latex_documents = [(master_doc, project + '.tex', project_title, [author], 'manual')]
latex_elements = {}

# Manual

man_pages = [(master_doc, _title.lower(), project_title, [author], 1)]

# Texinfo

texinfo_documents = [(master_doc, project, project_title, author, project, 'A lightweight Python library focused on finite-state, discrete-time Markov chains and hidden Markov models.', 'Miscellaneous')]


###########
# CLASSES #
###########

class _SphinxPostTransformDocutilsFixes(_sppt.SphinxPostTransform):

    """
    A class used for applying Docutils fixes.
    """

    default_priority = 0

    def run(self, **kwargs):

        for node in self.document.findall(_san.desc):

            if not node.hasattr('objtype'):
                continue

            objtype = node['objtype'].upper()

            if objtype != 'METHOD':
                continue

            node_desc_content = node[1]

            if not isinstance(node_desc_content, _san.desc_content):
                continue

            node_paragraph = node_desc_content[0]

            if not isinstance(node_paragraph, _dun.paragraph) or ':rtype:' not in node_paragraph.astext():
                continue

            node_paragraph_text = node_paragraph.children[0]

            if not isinstance(node_paragraph_text, _dun.Text):
                continue

            node_paragraph_text_value = node_paragraph_text.astext()
            node_paragraph_inline = node_paragraph.children[1]

            if ':rtype:' in node_paragraph_text_value and isinstance(node_paragraph_inline, _dun.inline):

                node_paragraph_new = _dun.paragraph('', node_paragraph_text_value.replace(':rtype:', '',).strip())
                node_desc_content.replace(node_paragraph, node_paragraph_new)

                field_name = _dun.field_name('', 'Return type')
                field_body = _dun.field_body('', _dun.paragraph('', '', node_paragraph_inline))
                field = _dun.field('', field_name, field_body)
                node_desc_content.append(_dun.field_list('', field))


class _SphinxPostTransformConstructors(_sppt.SphinxPostTransform):

    """
    A class used for applying post-transforms on constructors.
    """

    default_priority = 700

    def run(self, **kwargs):

        source = _osp.basename(self.document['source'])

        is_main_page = source in ('hidden_markov_model.rst', 'markov_chain.rst')
        is_secondary_page = bool(_re.fullmatch(r'(?:hidden_markov_model|markov_chain)_[A-Z_]+\.rst', source, flags=_re.IGNORECASE))

        if not is_main_page and not is_secondary_page:
            return

        for node in self.document.findall(_san.desc):

            if not node.hasattr('objtype'):
                continue

            objtype = node['objtype'].upper()

            if objtype != 'CLASS':
                continue

            node_desc_signature = node[0]

            if not isinstance(node_desc_signature, _san.desc_signature):
                continue

            node_desc_content = node[1]

            if not isinstance(node_desc_content, _san.desc_content):
                continue

            if is_secondary_page:

                for node_child in list(node_desc_signature):
                    if isinstance(node_child, _san.desc_parameterlist):
                        node_desc_signature.remove(node_child)

            nodes = list(node_desc_content.children)
            class_nodes = []

            for node_child in nodes:

                if isinstance(node_child, _san.desc):
                    break

                class_nodes.append(node_child)

            notation_nodes = []

            for index, node_child in enumerate(class_nodes):

                node_text = node_child.astext().strip()

                if not node_text.startswith('Mathematical Notation:'):
                    continue

                notation_nodes.append(node_child)

                if index + 1 < len(class_nodes):

                    node_next = class_nodes[index + 1]

                    if isinstance(node_next, _dun.bullet_list) or any(isinstance(child, _dun.bullet_list) for child in node_next.findall()):
                        notation_nodes.append(node_next)

                break

            if not notation_nodes:
                continue

            if is_main_page:
                nodes_to_remove = notation_nodes
            else:
                nodes_to_remove = [node_child for node_child in class_nodes if node_child not in notation_nodes]

            for node_child in nodes_to_remove:
                node_desc_content.remove(node_child)


class _SphinxPostTransformExceptions(_sppt.SphinxPostTransform):

    """
    A class used for applying post-transforms on exceptions.
    """

    default_priority = 700

    def run(self, **kwargs):

        for node in self.document.findall(_dun.strong):

            node_text = node.astext()

            if node_text.endswith('Error'):
                node_new = _dun.literal(text=node_text, classes=['xref', 'py', 'py-class'])
                node.parent.replace(node, node_new)


class _SphinxPostTransformLists(_sppt.SphinxPostTransform):

    """
    A class used for applying post-transforms on lists.
    """

    default_priority = 900

    def run(self, **kwargs):

        for node in self.document.findall(_dun.bullet_list):

            target = node.parent

            if target is None or not isinstance(target, _dun.paragraph):
                continue

            for child in target.children:
                if isinstance(child, _dun.Text) and child.astext() == ' – ':
                    target.remove(child)
                    break


class _SphinxPostTransformProperties(_sppt.SphinxPostTransform):

    """
    A class used for applying post-transforms on properties.
    """

    default_priority = 900

    def run(self, **kwargs):

        for node in self.document.findall(_san.desc_signature):

            parent = node.parent

            if parent is None or not isinstance(parent, _san.desc):
                continue

            if not parent.hasattr('objtype'):
                continue

            parent_objtype = parent['objtype'].upper()
            parent_is_method = parent_objtype == 'METHOD'
            parent_is_property = parent_objtype == 'PROPERTY'

            if not parent_is_method and not parent_is_property:
                continue

            nodes_to_remove = []

            for node_child in node:

                if isinstance(node_child, _san.desc_annotation):

                    node_child_text = node_child.astext().strip().upper()

                    if parent_is_method and node_child_text == 'STATIC':
                        nodes_to_remove.append(node_child)
                    elif parent_is_property and node_child_text == 'PROPERTY':
                        nodes_to_remove.append(node_child)

            for node_child in nodes_to_remove:
                node.remove(node_child)


class _SphinxPostTransformReturnTypes(_sppt.SphinxPostTransform):

    """
    A class used for applying post-transforms on return types.
    """

    default_priority = 700

    def run(self, **kwargs):

        for node in self.document.findall(_dun.field_name):

            node_text = node.astext().upper()

            if node_text == 'RETURN TYPE':
                node_new = _dun.field_name(text='Return Type')
                node.parent.replace(node, node_new)

        for node in self.document.findall(_san.desc):

            if (not node.hasattr('objtype')) or (node['objtype'].upper() != 'METHOD'):
                continue

            node_desc_content = node[-1]

            if not isinstance(node_desc_content, _san.desc_content):
                continue

            node_first = node_desc_content[0] if len(node_desc_content) > 0 else None

            if not isinstance(node_first, _dun.field_list):
                continue

            fields_to_move = [
                field for field in node_first
                if isinstance(field, _dun.field) and field[0].astext().upper() == 'RETURN TYPE'
            ]

            if not fields_to_move:
                continue

            for field in fields_to_move:
                node_first.remove(field)

            if len(node_first) == 0:
                node_desc_content.remove(node_first)

            node_last = node_desc_content[-1] if len(node_desc_content) > 0 else None

            if isinstance(node_last, _dun.field_list):
                target = node_last
            else:
                target = _dun.field_list()
                node_desc_content.append(target)

            for field in fields_to_move:
                target.append(field)


#############
# FUNCTIONS #
#############

# noinspection PyUnusedLocal
def _hook_autodoc_process_docstring(app, what, name, obj, options, lines):  # pylint: disable=unused-argument

    if (what != 'property') or (not isinstance(obj, property)):
        return

    getter = obj.fget

    if getter is None:
        return

    annotations = _tp.get_type_hints(getter)

    if 'return' not in annotations:
        return

    if any(line.strip().startswith(':rtype:') for line in lines):
        return

    annotation = _format_annotation(annotations['return'], app.config)

    if lines and lines[-1].strip():
        lines.append('')

    lines.append(f':rtype: {annotation}')


# noinspection PyUnusedLocal
def _hook_doctree_read(app, doctree):  # pylint: disable=unused-argument

    aliases = {
        'pydtmc.hidden_markov_model.HiddenMarkovModel': 'pydtmc.HiddenMarkovModel',
        'pydtmc.markov_chain.MarkovChain': 'pydtmc.MarkovChain'
    }

    for node in doctree.findall(_san.desc_signature):

        parent = node.parent

        if (not isinstance(parent, _san.desc)) or (parent.get('domain') != 'py') or (not parent.get('no-index')):
            continue

        module, fullname = node.get('module'), node.get('fullname')

        if module and fullname:

            anchor = f'{module}.{fullname}'

            if anchor not in doctree.ids:
                node['ids'].append(anchor)
                doctree.note_explicit_target(node)

    for node in doctree.findall(_san.pending_xref):

        if node.get('refdomain') != 'py':
            continue

        target = node.get('reftarget')

        if target in aliases:
            node['reftarget'] = aliases[target]


# noinspection PyUnusedLocal
def _hook_html_page_context(app, pagename, templatename, context, doctree):  # pylint: disable=unused-argument

    if doctree is None:
        return

    builder = app.builder
    indexer = getattr(builder, 'indexer', None)

    if (indexer is None) or (pagename not in indexer._titles):
        return

    relations = builder.relations
    relation = relations.get(pagename)

    if relation is None:
        return

    parent = relation[0]

    if parent is None or parent == builder.config.root_doc:
        return

    parent_title = builder.env.titles.get(parent)

    if parent_title is None:
        return

    # noinspection PyProtectedMember
    title = indexer._titles[pagename]
    prefix = parent_title.astext()

    if title and prefix:
        # noinspection PyProtectedMember
        indexer._titles[pagename] = f'{prefix} — {title}'


# noinspection PyUnusedLocal
def _hook_missing_reference(app, env, node, contnode):  # pylint: disable=unused-argument

    if node.get('refdomain') == 'py' and node.get('reftarget') == 'typing.Union':
        return _dun.reference('', '', contnode, refuri='https://docs.python.org/3/library/typing.html#typing.Union')

    return None


def _hook_builder_inited(app):

    inventories = _spei.InventoryAdapter(app.builder.env)

    for alias, target in app.config.intersphinx_aliases.items():

        alias_domain, alias_name = alias
        target_domain, target_name = target

        try:
            found = inventories.main_inventory[target_domain][target_name]
        except KeyError:
            found = None

        if found is not None:
            try:
                inventories.main_inventory[alias_domain][alias_name] = found
            except KeyError:
                continue


#########
# SETUP #
#########

def setup(app):

    app.add_config_value('intersphinx_aliases', {}, 'env')

    app.add_post_transform(_SphinxPostTransformDocutilsFixes)

    app.add_post_transform(_SphinxPostTransformConstructors)
    app.add_post_transform(_SphinxPostTransformExceptions)
    app.add_post_transform(_SphinxPostTransformReturnTypes)

    app.add_post_transform(_SphinxPostTransformLists)
    app.add_post_transform(_SphinxPostTransformProperties)

    app.connect('autodoc-process-docstring', _hook_autodoc_process_docstring, priority=700)
    app.connect('builder-inited', _hook_builder_inited, priority=500)
    app.connect('doctree-read', _hook_doctree_read, priority=500)
    app.connect('html-page-context', _hook_html_page_context, priority=500)
    app.connect('missing-reference', _hook_missing_reference, priority=500)
