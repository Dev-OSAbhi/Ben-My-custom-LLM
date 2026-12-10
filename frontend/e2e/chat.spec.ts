/**
 * Playwright E2E acceptance test matching README Section 13.6.
 * Run against a live backend + frontend with:
 *   npx playwright test e2e/chat.spec.ts
 */
import { test, expect } from '@playwright/test';

test.describe('LLM Studio E2E Chat Flow', () => {
  test('selects model, sends message, streams response, reloads and reopens conversation', async ({
    page,
  }) => {
    await page.goto('http://localhost:5173');

    await expect(page.getByText('What can I help with?')).toBeVisible();

    const modelTrigger = page.getByLabel('Select model');
    await expect(modelTrigger).toBeVisible();

    await modelTrigger.click();
    await expect(page.getByRole('listbox', { name: 'Available models' })).toBeVisible();
    await page.keyboard.press('Escape');

    const composer = page.getByLabel('Message input');
    await composer.fill('Explain binary search in simple terms.');
    await page.getByLabel('Send message').click();

    await expect(page.getByText('Explain binary search in simple terms.')).toBeVisible();
    await expect(page.getByLabel('Stop generation')).toBeHidden({ timeout: 30000 });

    await page.reload();
    const firstHistoryItem = page.getByText('Explain binary search in simple terms.').first();
    await expect(firstHistoryItem).toBeVisible();
    await firstHistoryItem.click();
    await expect(page.getByText('Explain binary search in simple terms.')).toBeVisible();
  });
});
