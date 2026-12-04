/*---------------------------------------------------------------------------------------------
 *  Copyright (c) Microsoft Corporation. All rights reserved.
 *  Licensed under the MIT License. See License.txt in the project root for license information.
 *--------------------------------------------------------------------------------------------*/

import { groupByMap } from '../../../../base/common/collections.js';
import { getMediaMime } from '../../../../base/common/mime.js';
import { basename } from '../../../../base/common/path.js';
import { hasKey } from '../../../../base/common/types.js';
import { URI } from '../../../../base/common/uri.js';
import { generateUuid } from '../../../../base/common/uuid.js';
import { toAgentMessageDelegationMeta } from '../../common/meta/agentMessageDelegationMeta.js';
import { toHostSnapshotAttachmentMeta } from '../../common/meta/agentSnapshotAttachmentMeta.js';
import { toToolCallMeta } from '../../common/meta/agentToolCallMeta.js';
import { subagentChatUri, type ChatUriFormat } from '../../common/agentHostChatMinting.js';
import { subagentChatTitle } from '../../common/agent.js';
import { SessionServerToolName } from '../../common/serverToolNames.js';
import { uuidFromSha1 } from '../../common/agentHostChatIdentity.js';
import {
	MessageKind,
	MessageAttachmentKind,
	ResponsePartKind,
	ToolCallConfirmationReason,
	ToolCallStatus,
	ToolResultContentType,
	type ResponsePart,
	type ToolCallCompletedState,
	type ToolCallResponsePart,
	type ToolResultContent,
	type Turn,
	type MessageResourceAttachment,
	type ModelSelection,
} from '../../common/state/sessionState.js';
import {
	describeFileChange,
	describeWebSearch,
	codexCompactionLabels,
	codexImageGenerationLabels,
	codexImageGenerationToolInput,
	fileChangeOutput,
	mapCodexTurnError,
	turnStateFromStatus,
	webSearchInvocationMessage,
	webSearchPastTenseMessage,
} from './codexMapAppServerEvents.js';
import { unwrapShellInvocation } from './codexShellCommand.js';
import { parseCodexDelegation } from './codexDelegation.js';
import { buildCodexThreadOpenLink, extractCodexCreatedThreadDirectives, getCodexThreadCoordinationCall, type ICodexThreadCoordinationCall } from './codexThreadCoordination.js';
import { getServerToolDisplay } from '../shared/serverToolGroups.js';
import type { Thread } from './protocol/generated/v2/Thread.js';
import type { ThreadItem } from './protocol/generated/v2/ThreadItem.js';
import type { Turn as CodexTurn } from './protocol/generated/v2/Turn.js';

/**
 * Reconstruct protocol {@link Turn}s from codex's `thread/read` response.
 *
 * Codex stores each conversation as a stream of {@link CodexTurn}, each
 * with an array of {@link ThreadItem}s. We collapse that into the agent
 * host's turn shape: each user message opens a turn; subsequent assistant
 * items become response parts on that turn until `turn/completed` closes it.
 *
 * Produces:
 *  - `userMessage`      → opens a `Turn` with `userMessage: { text }`
 *  - `agentMessage`     → `MarkdownResponsePart` with the full text
 *  - `reasoning`        → `ReasoningResponsePart` for each nonblank summary or text entry
 *  - `commandExecution` → completed terminal `ToolCallResponsePart`
 *  - `webSearch`        → completed web-search `ToolCallResponsePart`
 *  - `imageGeneration`  → completed image-generation `ToolCallResponsePart`
 *  - `fileChange`       → completed file-edit `ToolCallResponsePart`
 *  - thread coordination tools → completed session-link `ToolCallResponsePart`
 *  - discovered child threads → completed subagent `ToolCallResponsePart`
 *  - `contextCompaction` → completed compaction `ToolCallResponsePart`
 *  - everything else    → currently dropped (plan/mcp/collab)
 *
 * Mirrors the live mapper's translation kernel — including the sandbox
 * pre-flight coalescing (see {@link codexMapAppServerEvents}) — so restored
 * sessions render identically to active ones. Each restored shell tool call is
 * also appended to `commands`, when given, with the output it shows.
 */
export function replayThreadToTurns(thread: Thread, {
	modelsByTurnId,
	coordinationByTurnId,
	commands,
	subagents,
	segmentSubagentTurns,
}: {
	readonly modelsByTurnId?: ReadonlyMap<string, ModelSelection>;
	readonly coordinationByTurnId?: ReadonlyMap<string, readonly ICodexThreadCoordinationCall[]>;
	readonly commands?: ICodexReplayedCommand[];
	readonly subagents?: readonly ICodexSubagentLink[];
	/** Split a child turn at each delivered user message so follow-up requests appear separately. */
	readonly segmentSubagentTurns?: boolean;
} = {}): Turn[] {
	const turns: Turn[] = [];
	const subagentsByTurnId = subagents?.length ? groupByMap([...subagents], link => link.parentTurnId) : undefined;
	for (const codexTurn of thread.turns ?? []) {
		const segments = segmentSubagentTurns ? segmentTurnItems(codexTurn.items ?? []) : [codexTurn.items ?? []];
		const nativeModel = modelsByTurnId?.get(codexTurn.id);
		const nativeCoordination = coordinationByTurnId?.get(codexTurn.id);
		for (const [index, items] of segments.entries()) {
			const segmentId = index === 0 ? codexTurn.id : compositeSegmentId(codexTurn.id, items[0].id);
			const isLast = index === segments.length - 1;
			const segmentTurn: CodexTurn = segments.length === 1 ? { ...codexTurn, items } : {
				...codexTurn,
				items,
				startedAt: index === 0 ? codexTurn.startedAt : null,
				completedAt: null,
				durationMs: null,
				status: isLast ? codexTurn.status : 'completed',
				error: isLast ? codexTurn.error : null,
			};
			const turn = replayTurnToTurn(
				segmentTurn,
				modelsByTurnId?.get(segmentId) ?? nativeModel,
				index === 0 ? nativeCoordination : undefined,
				commands,
				index === 0 ? subagentsByTurnId?.get(codexTurn.id) : undefined,
			);
			if (turn) {
				turn.id = segmentId;
				turns.push(turn);
			}
		}
	}
	return turns;
}

/** Each distinct input starts a segment. Keep progress that predates the first input. */
function segmentTurnItems(items: readonly ThreadItem[]): ThreadItem[][] {
	const segments: ThreadItem[][] = [];
	let current: ThreadItem[] = [];
	const seenPrompts = new Set<string>();
	for (const item of items) {
		if (item.type === 'userMessage') {
			if (seenPrompts.has(item.id)) {
				continue;
			}
			seenPrompts.add(item.id);
			if (current.length > 0) {
				segments.push(current);
				current = [];
			}
		}
		current.push(item);
	}
	segments.push(current);
	return segments;
}

function compositeSegmentId(turnId: string, itemId: string): string {
	return `${turnId}/item:${itemId.length}:${itemId}`;
}

/** A completed `commandExecution` item narrowed to its terminal fields. */
type CommandExecutionItem = Extract<ThreadItem, { type: 'commandExecution' }>;

/** A restored shell tool call, with the output and exit code of the command it shows. */
export interface ICodexReplayedCommand {
	readonly toolCall: ToolCallCompletedState;
	readonly output: string;
	readonly exitCode: number | null;
}

/** Host identity needed to reconstruct deterministic subagent links from native history. */
export interface ICodexSubagentHistoryContext {
	/** Exact chat whose transcript is being restored. */
	readonly parentChat: string;
	/** Session that owns the chat and its private child rows. */
	readonly ownerSession: string;
	/** Chat-URI spelling used by the owner. */
	readonly format: ChatUriFormat;
}

/** A deterministic historical route from a parent chat to one native Codex child thread. */
export interface ICodexSubagentLink {
	readonly parentChat: string;
	readonly parentThreadId: string;
	readonly parentTurnId: string;
	readonly childThreadId: string;
	readonly childChat: string;
	readonly toolCallId: string;
	readonly title: string;
	readonly agentName?: string;
	readonly description?: string;
}

/** Stable host identity for a child discovered from native history. */
function codexSubagentToolCallId(parentChat: string, childThreadId: string): string {
	return `codex.subagent.${uuidFromSha1(`${parentChat}\0${childThreadId}`)}`;
}

/**
 * Collects one historical route per native child thread. Explicit `spawnAgent` collab rows win over activity rows;
 * activity rows supply older children that never recorded a collab item. Repeated rows across turns or history pages
 * are folded by child thread id, and the host chat identity is derived only from the parent chat and that native id.
 */
export function collectCodexSubagentLinks(thread: Thread, context: ICodexSubagentHistoryContext): ICodexSubagentLink[] {
	interface ICandidate {
		readonly link: ICodexSubagentLink;
		readonly source: 'collab' | 'activity';
		readonly started: boolean;
	}

	const candidates = new Map<string, ICandidate>();
	const remember = (childThreadId: string, candidate: ICandidate): void => {
		const existing = candidates.get(childThreadId);
		if (!existing) {
			candidates.set(childThreadId, candidate);
			return;
		}
		if (candidate.source === 'collab' && existing.source === 'activity') {
			candidates.set(childThreadId, candidate);
		} else if (candidate.source === 'activity' && existing.source === 'activity' && candidate.started && !existing.started) {
			candidates.set(childThreadId, candidate);
		}
	};

	for (const codexTurn of thread.turns ?? []) {
		for (const item of codexTurn.items ?? []) {
			if (item.type === 'collabAgentToolCall') {
				// A spawn row belongs to the sender thread. Never turn a child history row into a link for another parent.
				if (item.tool !== 'spawnAgent' || item.senderThreadId !== thread.id) {
					continue;
				}
				const description = item.prompt || undefined;
				const agentName = item.model || 'codex';
				const title = item.model || 'Subagent';
				const seen = new Set<string>();
				for (const childThreadId of item.receiverThreadIds) {
					if (!childThreadId || childThreadId === thread.id || seen.has(childThreadId)) {
						continue;
					}
					seen.add(childThreadId);
					const toolCallId = codexSubagentToolCallId(context.parentChat, childThreadId);
					remember(childThreadId, {
						source: 'collab',
						started: false,
						link: {
							parentChat: context.parentChat,
							parentThreadId: thread.id,
							parentTurnId: codexTurn.id,
							childThreadId,
							childChat: subagentChatUri(context.format, context.ownerSession, context.parentChat, toolCallId),
							toolCallId,
							title,
							agentName,
							...(description ? { description } : {}),
						},
					});
				}
				continue;
			}

			if (item.type !== 'subAgentActivity' || !item.agentThreadId || item.agentThreadId === thread.id) {
				continue;
			}
			const toolCallId = codexSubagentToolCallId(context.parentChat, item.agentThreadId);
			const agentName = basename(item.agentPath) || item.model || undefined;
			remember(item.agentThreadId, {
				source: 'activity',
				started: item.kind === 'started',
				link: {
					parentChat: context.parentChat,
					parentThreadId: thread.id,
					parentTurnId: codexTurn.id,
					childThreadId: item.agentThreadId,
					childChat: subagentChatUri(context.format, context.ownerSession, context.parentChat, toolCallId),
					toolCallId,
					title: subagentChatTitle(undefined, agentName),
					...(agentName ? { agentName } : {}),
				},
			});
		}
	}
	return Array.from(candidates.values(), candidate => candidate.link);
}

function subagentResponsePart(link: ICodexSubagentLink): ToolCallResponsePart {
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: link.toolCallId,
			toolName: 'codex.spawnAgent',
			displayName: 'Spawn agent',
			invocationMessage: 'Spawning agent',
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success: true,
			pastTenseMessage: 'Spawned agent',
			_meta: toToolCallMeta({
				toolKind: 'subagent',
				...(link.description ? { subagentDescription: link.description } : {}),
				...(link.agentName ? { subagentAgentName: link.agentName } : {}),
			}),
			content: [{
				type: ToolResultContentType.Subagent,
				resource: link.childChat,
				title: link.title,
				...(link.agentName ? { agentName: link.agentName } : {}),
				...(link.description ? { description: link.description } : {}),
			}],
		},
	};
}

function replayTurnToTurn(codexTurn: CodexTurn, model: ModelSelection | undefined, rolloutCoordination: readonly ICodexThreadCoordinationCall[] | undefined, commands: ICodexReplayedCommand[] | undefined, subagents?: readonly ICodexSubagentLink[]): Turn | undefined {
	let userText = '';
	const userAttachments: MessageResourceAttachment[] = [];
	const parts: ResponsePart[] = [];
	const linkedCreatedThreadIds = new Set<string>();
	const remainingRolloutCoordination = new Map<string, number>();
	for (const coordination of rolloutCoordination ?? []) {
		const key = threadCoordinationKey(coordination);
		remainingRolloutCoordination.set(key, (remainingRolloutCoordination.get(key) ?? 0) + 1);
		if (coordination.toolName === SessionServerToolName.CreateSession) {
			linkedCreatedThreadIds.add(coordination.targetThreadId);
		}
		parts.push(threadCoordinationToolCallPart(coordination));
	}
	// Separate consecutive agent messages so the chat model's separator-less
	// markdown coalescing keeps a following heading on its own line.
	let agentMessageCount = 0;
	// A successful command that produced no output may be a sandbox pre-flight
	// that codex immediately re-ran under an approval prompt (same command, new
	// item). Defer emitting it so the re-run can coalesce into a single box —
	// mirroring the live mapper's `pendingPreflight` state machine.
	let pendingPreflight: { command: string; item: CommandExecutionItem } | undefined;
	const pushShellToolCall = (item: CommandExecutionItem, command: string, toolCallId = item.id) => {
		const toolCall = shellToolCall(item, command, toolCallId);
		parts.push({ kind: ResponsePartKind.ToolCall, toolCall });
		commands?.push({ toolCall, output: item.aggregatedOutput ?? '', exitCode: item.exitCode });
	};
	const flushPreflight = () => {
		if (pendingPreflight) {
			pushShellToolCall(pendingPreflight.item, pendingPreflight.command);
			pendingPreflight = undefined;
		}
	};

	for (const item of codexTurn.items ?? []) {
		if (item.type === 'commandExecution') {
			const command = unwrapShellInvocation(item.command ?? '');
			if (pendingPreflight && pendingPreflight.item.command === item.command) {
				// Escalated re-run of the deferred pre-flight: render only this
				// item (it carries the real output/approval), dropping the
				// output-less pre-flight box. The box keeps the pre-flight's
				// identity, as it does live.
				const toolCallId = pendingPreflight.item.id;
				pendingPreflight = undefined;
				pushShellToolCall(item, command, toolCallId);
				continue;
			}
			flushPreflight();
			const success = item.status === 'completed' && (item.exitCode === 0 || item.exitCode === null);
			const output = item.aggregatedOutput ?? '';
			if (success && !output) {
				pendingPreflight = { command, item };
				continue;
			}
			pushShellToolCall(item, command);
			continue;
		}

		// Any other item supersedes a deferred pre-flight: finalize it first so
		// a genuinely output-less command still renders as a single box.
		flushPreflight();

		if (item.type === 'userMessage') {
			const collected: string[] = [];
			for (const c of item.content) {
				if (c.type === 'text') {
					collected.push(c.text);
				} else if (c.type === 'localImage') {
					userAttachments.push(imageAttachment(c.path));
				}
			}
			if (collected.length > 0) {
				userText = collected.join('\n\n');
			}
		} else if (item.type === 'agentMessage') {
			const message = extractCodexCreatedThreadDirectives(item.text ?? '');
			if (message.text.length > 0) {
				const separator = agentMessageCount > 0 ? '\n\n' : '';
				agentMessageCount++;
				parts.push({
					kind: ResponsePartKind.Markdown,
					id: generateUuid(),
					content: separator + message.text,
				});
			}
			for (const threadId of message.threadIds) {
				if (!linkedCreatedThreadIds.has(threadId)) {
					linkedCreatedThreadIds.add(threadId);
					parts.push(threadCoordinationToolCallPart({
						toolName: SessionServerToolName.CreateSession,
						targetThreadId: threadId,
						openLink: buildCodexThreadOpenLink(threadId),
						toolInput: { prompt: getServerToolPastTenseMessage(SessionServerToolName.CreateSession) },
					}));
				}
			}
		} else if (item.type === 'reasoning') {
			// Match the live mapper, which creates a part for each summary or text index.
			for (const content of [...item.summary, ...item.content]) {
				if (content.trim().length > 0) {
					parts.push({ kind: ResponsePartKind.Reasoning, id: generateUuid(), content });
				}
			}
		} else if (item.type === 'webSearch') {
			parts.push(webSearchToolCallPart(item));
		} else if (item.type === 'imageGeneration') {
			parts.push(imageGenerationToolCallPart(item));
		} else if (item.type === 'fileChange') {
			parts.push(fileChangeToolCallPart(item));
		} else if (item.type === 'dynamicToolCall') {
			const coordination = getCodexThreadCoordinationCall(item);
			if (coordination) {
				const key = threadCoordinationKey(coordination);
				const duplicateCount = remainingRolloutCoordination.get(key) ?? 0;
				if (duplicateCount > 0) {
					remainingRolloutCoordination.set(key, duplicateCount - 1);
				} else {
					if (coordination.toolName === SessionServerToolName.CreateSession) {
						linkedCreatedThreadIds.add(coordination.targetThreadId);
					}
					parts.push(threadCoordinationToolCallPart(coordination));
				}
			}
		} else if (item.type === 'contextCompaction') {
			if (!userText) {
				userText = '/compact';
			}
			parts.push(compactionToolCallPart());
		}
		// Other item types (plan/mcpToolCall/collabAgentToolCall/…)
		// are not yet reconstructed in replay.
	}
	flushPreflight();
	for (const link of subagents ?? []) {
		parts.push(subagentResponsePart(link));
	}
	const legacyImages = extractLegacySnapshotImages(userText);
	userText = legacyImages.text;
	userAttachments.push(...legacyImages.attachments);
	const delegation = parseCodexDelegation(userText);

	// If we got nothing recognizable, drop the turn — there's nothing for
	// the UI to render.
	if (!userText && userAttachments.length === 0 && parts.length === 0) {
		return undefined;
	}
	if (codexTurn.status === 'failed' && codexTurn.error) {
		parts.push({ kind: ResponsePartKind.Error, error: mapCodexTurnError(codexTurn.error) });
	}
	return {
		id: codexTurn.id,
		...codexTurnTiming(codexTurn),
		message: {
			text: delegation?.input ?? userText,
			origin: { kind: MessageKind.User },
			...(userAttachments.length > 0 ? { attachments: userAttachments } : {}),
			...(model ? { model } : {}),
			...(delegation ? { _meta: toAgentMessageDelegationMeta({ sourceThreadId: delegation.sourceThreadId }) } : {}),
		},
		responseParts: parts,
		usage: model ? { model: model.id } : undefined,
		state: turnStateFromStatus(codexTurn.status),
	};
}

const legacySnapshotImageMention = /^@(?<path>.+) \(read-only snapshot \u2014 do not edit this file\)$/;
const sessionSnapshotPath = /(?:^|[\\/])agentSessionData[\\/][^\\/]+[\\/]attachments[\\/][^\\/]+[\\/][^\\/]+$/i;

function extractLegacySnapshotImages(text: string): { text: string; attachments: MessageResourceAttachment[] } {
	const attachments: MessageResourceAttachment[] = [];
	const textChunks = text.split('\n\n').filter(chunk => {
		const imagePath = legacySnapshotImageMention.exec(chunk)?.groups?.path;
		if (!imagePath || !sessionSnapshotPath.test(imagePath) || !getMediaMime(imagePath)?.startsWith('image/')) {
			return true;
		}
		attachments.push(imageAttachment(imagePath));
		return false;
	});
	return { text: textChunks.join('\n\n'), attachments };
}

function imageAttachment(path: string): MessageResourceAttachment {
	const contentType = getMediaMime(path);
	return {
		type: MessageAttachmentKind.Resource,
		uri: URI.file(path).toString(),
		label: basename(path),
		displayKind: 'image',
		...(sessionSnapshotPath.test(path) ? { _meta: toHostSnapshotAttachmentMeta(contentType) } : {}),
	};
}

function threadCoordinationToolCallPart(coordination: ICodexThreadCoordinationCall): ToolCallResponsePart {
	const display = getServerToolDisplay(coordination.toolName, coordination.toolInput, { text: coordination.openLink, success: true });
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: generateUuid(),
			toolName: coordination.toolName,
			displayName: display?.displayName ?? coordination.toolName,
			invocationMessage: display?.invocationMessage ?? coordination.toolName,
			toolInput: JSON.stringify(coordination.toolInput, null, 2),
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success: true,
			pastTenseMessage: display?.pastTenseMessage ?? coordination.toolName,
			content: [{ type: ToolResultContentType.Text, text: coordination.openLink }],
		},
	};
}

function threadCoordinationKey(coordination: ICodexThreadCoordinationCall): string {
	return `${coordination.toolName}\0${coordination.targetThreadId}`;
}

function getServerToolPastTenseMessage(toolName: SessionServerToolName.CreateSession): string {
	const pastTenseMessage = getServerToolDisplay(toolName, {})?.pastTenseMessage;
	return typeof pastTenseMessage === 'string' ? pastTenseMessage : pastTenseMessage?.markdown ?? toolName;
}

/** Restores turn timing from codex's persisted thread: Unix-second stamps widen to ISO 8601 `startedAt` plus a millisecond `duration`. */
function codexTurnTiming(codexTurn: CodexTurn): { startedAt?: string; duration?: number } {
	const startedAtSeconds = codexTurn.startedAt;
	if (typeof startedAtSeconds !== 'number' || !Number.isFinite(startedAtSeconds)) {
		return {};
	}
	const duration = typeof codexTurn.durationMs === 'number' && Number.isFinite(codexTurn.durationMs) && codexTurn.durationMs >= 0
		? codexTurn.durationMs
		: typeof codexTurn.completedAt === 'number' && Number.isFinite(codexTurn.completedAt)
			? Math.max(0, (codexTurn.completedAt - startedAtSeconds) * 1000)
			: undefined;
	return {
		startedAt: new Date(startedAtSeconds * 1000).toISOString(),
		...(duration !== undefined ? { duration } : {}),
	};
}

function textContent(output: string): ToolResultContent[] | undefined {
	return output ? [{ type: ToolResultContentType.Text, text: output }] : undefined;
}

function shellToolCall(item: CommandExecutionItem, command: string, toolCallId: string): ToolCallCompletedState {
	const success = item.status === 'completed' && (item.exitCode === 0 || item.exitCode === null);
	const output = item.aggregatedOutput ?? '';
	const exit = item.exitCode;
	const pastTense = success
		? `Ran \`${command}\``
		: exit !== null
			? `Ran \`${command}\` (exit ${exit})`
			: `Ran \`${command}\` (failed)`;
	return {
		status: ToolCallStatus.Completed,
		toolCallId,
		toolName: 'shell',
		displayName: 'Run shell command',
		_meta: toToolCallMeta({ toolKind: 'terminal' }),
		invocationMessage: command,
		toolInput: command,
		confirmed: ToolCallConfirmationReason.NotNeeded,
		success,
		pastTenseMessage: pastTense,
		content: textContent(output),
		error: success ? undefined : { message: exit !== null ? `Exit code ${exit}` : 'Command failed' },
	};
}

function webSearchToolCallPart(item: Extract<ThreadItem, { type: 'webSearch' }>): ToolCallResponsePart {
	const query = describeWebSearch(item.query, item.action);
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: generateUuid(),
			toolName: 'web_search',
			displayName: 'Web search',
			_meta: toToolCallMeta({ toolKind: 'search' }),
			invocationMessage: webSearchInvocationMessage(query),
			toolInput: query,
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success: true,
			pastTenseMessage: webSearchPastTenseMessage(query),
		},
	};
}

function imageGenerationToolCallPart(item: Extract<ThreadItem, { type: 'imageGeneration' }>): ToolCallResponsePart {
	const imageData = hasKey(item, { result: true }) ? item.result : undefined;
	const success = item.status === 'completed' && !!(hasKey(item, { result: true }) ? item.result : item.fileId);
	const labels = codexImageGenerationLabels(item.status);
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: generateUuid(),
			toolName: 'image_gen.imagegen',
			displayName: labels.displayName,
			invocationMessage: labels.invocationMessage,
			toolInput: codexImageGenerationToolInput(item.revisedPrompt),
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success,
			pastTenseMessage: success ? labels.pastTenseMessage : labels.failedMessage,
			content: success && imageData ? [{ type: ToolResultContentType.EmbeddedResource, data: imageData, contentType: 'image/png' }] : undefined,
			error: success ? undefined : { message: labels.errorMessage },
		},
	};
}

function fileChangeToolCallPart(item: Extract<ThreadItem, { type: 'fileChange' }>): ToolCallResponsePart {
	const success = item.status === 'completed';
	const summary = describeFileChange(item.changes) || 'Apply file changes';
	const output = fileChangeOutput(item.changes);
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: generateUuid(),
			toolName: 'file_edit',
			displayName: 'Apply file changes',
			invocationMessage: summary,
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success,
			pastTenseMessage: success ? summary : 'Failed to apply file changes',
			content: textContent(output),
			error: success ? undefined : { message: `Patch ${item.status}` },
		},
	};
}

function compactionToolCallPart(): ToolCallResponsePart {
	const labels = codexCompactionLabels();
	return {
		kind: ResponsePartKind.ToolCall,
		toolCall: {
			status: ToolCallStatus.Completed,
			toolCallId: generateUuid(),
			toolName: 'compact',
			displayName: labels.displayName,
			invocationMessage: labels.invocationMessage,
			confirmed: ToolCallConfirmationReason.NotNeeded,
			success: true,
			pastTenseMessage: labels.pastTenseMessage,
		},
	};
}
